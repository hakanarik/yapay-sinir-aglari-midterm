"""Aşama 2 doğrulama: veri sızıntısı, adaylar, optimizers ve best-weight restore."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.mlp import BinaryMLP
from src.preprocessing import (PreprocessingOptions, build_preprocessor,
                               transform_float32, validate_features)
from src.training import (load_training_candidates, predict_proba,
                          split_fit_monitor, train_mlp)


def synthetic_features(n=112):
    i = np.arange(n)
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        col: (rng.normal(loc=j * 5, scale=2, size=n) + i * 0.02)
        for j, col in enumerate(NUMERIC_FEATURES)
    })
    X["pdays"] = np.where(i % 2 == 0, 999, 3)
    for k, col in enumerate(CATEGORICAL_FEATURES):
        X[col] = np.where(i % 5 == 0, "unknown", np.where(i % 2 == 0, "A", "B"))
    # Ensure both classes in train/monitor
    y = pd.Series((i % 6 == 0).astype(np.int8))
    return X, y


def test_manual_candidates_are_exact_controls():
    cs = load_training_candidates("configs/manual_candidates.json")
    assert [c.id for c in cs] == [f"M{i}" for i in range(1, 7)]
    reference = cs[0].__dict__
    expected_diffs = [set(), {"id", "optimizer"}, {"id", "optimizer"},
                      {"id", "scaler"}, {"id", "hidden_layers"}, {"id", "scheduler"}]
    for c, expected in zip(cs, expected_diffs):
        assert {k for k, v in c.__dict__.items() if reference[k] != v} == expected
        assert not c.clip and c.batch_size == 64 and c.dropout == 0
        assert c.weight_decay == 0.0001 and c.learning_rate == 0.001


def test_mlp_single_logit_and_parameter_count():
    model = BinaryMLP(19, hidden_layers=(32,), activation="relu")
    assert model(torch.ones(7, 19)).shape == (7,)
    assert model.trainable_parameters == (19 * 32 + 32) + (32 + 1)
    deep = BinaryMLP(19, hidden_layers=(64, 32), activation="tanh", dropout=0.2)
    assert deep(torch.zeros(7, 19)).shape == (7,)
    assert deep.trainable_parameters > model.trainable_parameters
    with pytest.raises(ValueError):
        BinaryMLP(19, hidden_layers=(0,))


def test_unknown_preserved_and_unseen_category_ignored():
    X, _ = synthetic_features(50)
    prep = build_preprocessor(PreprocessingOptions(scaler="StandardScaler"))
    prep.fit(X.iloc[:35])
    enc = prep.named_transformers_["categorical"].named_steps["one_hot"]
    assert "unknown" in enc.categories_[0]
    held_out = X.iloc[[40]].copy()
    held_out["job"] = "CATEGORY_NEVER_SEEN"
    arr = transform_float32(prep, held_out)
    assert np.isfinite(arr).all()
    assert arr.shape[1] == len(prep.get_feature_names_out())
    cat_name = [i for i, feature in enumerate(prep.get_feature_names_out()) if feature.startswith("categorical__job_")]
    assert arr[0, cat_name].sum() == 0


def test_numeric_fit_scope_and_pdays_semantic_protected():
    X, _ = synthetic_features(60)
    fit_X = X.iloc[:40].copy()
    held_X = X.iloc[40:45].copy()
    held_X.loc[:, "age"] = 9e6
    held_X.loc[:, "pdays"] = 999
    fit_X.loc[fit_X.index[-1], "age"] = 800
    prep = build_preprocessor(PreprocessingOptions(scaler="StandardScaler", clip=True))
    prep.fit(fit_X)
    num_pipe = prep.named_transformers_["numeric"]
    clipper = num_pipe.named_steps["clipper"]
    assert np.isneginf(clipper.lower_[NUMERIC_FEATURES.index("pdays")])
    assert np.isposinf(clipper.upper_[NUMERIC_FEATURES.index("pdays")])
    # Original special value survives clipping (though scaler may rescale it).
    imputed = num_pipe.named_steps["median_imputer"].transform(held_X[list(NUMERIC_FEATURES)])
    assert clipper.transform(imputed)[0, NUMERIC_FEATURES.index("pdays")] == 999
    assert clipper.transform(imputed)[0, NUMERIC_FEATURES.index("age")] <= clipper.upper_[NUMERIC_FEATURES.index("age")]
    # test/monitor values must not shift fit-derived threshold
    previous_hi = clipper.upper_.copy()
    transform_float32(prep, held_X)
    np.testing.assert_allclose(clipper.upper_, previous_hi)


def test_forbidden_columns_rejected():
    X, _ = synthetic_features()
    with pytest.raises(ValueError, match="duration"):
        validate_features(X.assign(duration=5))
    with pytest.raises(ValueError, match="duration"):
        validate_features(X.assign(y=0))


def test_fit_monitor_is_deterministic_and_stratified():
    _, y = synthetic_features()
    a, b = split_fit_monitor(y, seed=31434)
    a2, b2 = split_fit_monitor(y, seed=31434)
    np.testing.assert_array_equal(a, a2)
    np.testing.assert_array_equal(b, b2)
    assert set(a).isdisjoint(set(b))
    assert sorted(np.r_[a, b].tolist()) == list(range(len(y)))
    assert abs(y.iloc[a].mean() - y.iloc[b].mean()) < 0.03


@pytest.mark.parametrize("optimizer", ["AdamW", "Adam", "SGD+Momentum"])
def test_train_optimizers_restore_best_weights_and_logs(optimizer, tmp_path):
    X, y = synthetic_features()
    c = replace(load_training_candidates("configs/manual_candidates.json")[0], optimizer=optimizer)
    report = tmp_path / f"{optimizer}.csv"
    result = train_mlp(X, y, c, monitor_seed=31434, weight_seed=31429,
                       data_order_seed=31429, max_epochs=3, log_path=report)
    assert report.exists()
    assert 1 <= result.best_epoch <= result.stopped_epoch <= 3
    assert np.isclose(result.best_monitor_loss, result.restored_monitor_loss, atol=1e-6)
    assert result.history.shape[0] == result.stopped_epoch
    assert set(result.history.columns) >= {"epoch", "train_bce_loss", "monitor_bce_loss", "lr_used", "lr_next_epoch"}
    probs = predict_proba(result, X.iloc[:12])
    assert len(probs) == 12 and np.all((0 <= probs) & (probs <= 1))


def test_monitors_never_used_for_fit_statistics_or_categories():
    X, y = synthetic_features(90)
    fit, monitor = split_fit_monitor(y, seed=31434)
    X.loc[X.index[monitor], "job"] = "MONITOR_ONLY_CATEGORY"
    X.loc[X.index[monitor], "age"] = 1e9
    config = load_training_candidates("configs/manual_candidates.json")[0]
    result = train_mlp(X, y, config, monitor_seed=31434, weight_seed=31429,
                       data_order_seed=31429, max_epochs=2)
    num = result.preprocessor.named_transformers_["numeric"]
    learned_median = num.named_steps["median_imputer"].statistics_[NUMERIC_FEATURES.index("age")]
    assert np.isclose(learned_median, X.iloc[fit]["age"].median())
    categories = result.preprocessor.named_transformers_["categorical"].named_steps["one_hot"].categories_
    assert "MONITOR_ONLY_CATEGORY" not in categories[CATEGORICAL_FEATURES.index("job")]
    assert set(result.fit_positions) == set(fit)
    assert set(result.monitor_positions) == set(monitor)


def test_scheduler_off_and_fixed_learning_rate():
    X, y = synthetic_features()
    c = load_training_candidates("configs/manual_candidates.json")[-1]
    assert c.id == "M6" and c.scheduler is False
    r = train_mlp(X, y, c, monitor_seed=31434, weight_seed=31429,
                  data_order_seed=31429, max_epochs=3)
    assert r.history.lr_used.eq(0.001).all()
    assert r.history.lr_next_epoch.eq(0.001).all()


def test_reproducible_fixed_seeds():
    X, y = synthetic_features()
    c = load_training_candidates("configs/manual_candidates.json")[0]
    kwargs = dict(monitor_seed=31434, weight_seed=31429, data_order_seed=31429, max_epochs=2)
    first = train_mlp(X, y, c, **kwargs)
    second = train_mlp(X, y, c, **kwargs)
    np.testing.assert_allclose(first.history.monitor_bce_loss, second.history.monitor_bce_loss, atol=1e-8)
    np.testing.assert_allclose(predict_proba(first, X.iloc[:8]), predict_proba(second, X.iloc[:8]), atol=1e-8)


def test_invalid_epoch_and_target_rejected():
    X, y = synthetic_features()
    c = load_training_candidates("configs/manual_candidates.json")[0]
    with pytest.raises(ValueError):
        train_mlp(X, y, c, monitor_seed=31434, weight_seed=31429,
                  data_order_seed=31429, max_epochs=151)
    with pytest.raises(ValueError):
        train_mlp(X, pd.Series(np.zeros(len(y))), c, monitor_seed=31434,
                  weight_seed=31429, data_order_seed=31429)
