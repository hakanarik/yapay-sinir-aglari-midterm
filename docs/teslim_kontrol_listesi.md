# Son teslim kontrol listesi — Öğrenci 264329400

Bu liste, hocanın 100 puanlık değerlendirme rubriğine göre teslim edilen dosyaların izini gösterir; not garantisi değildir.

| Rubrik konusu | Puan | Kanıt dosyaları |
|---|---:|---|
| Veri, seed/split, development-only EDA | 15 | `01_eda.ipynb`, `src/data.py`, `results/dataset_split.csv`, `results/split_manifest.json`, `results/eda_*` |
| Fold-local preprocessing, sızıntı kontrolü, referans modeller | 15 | `src/preprocessing.py`, `src/reference_models.py`, `tests/test_protocol.py`, `tests/test_training.py` |
| MLP, optimizer, scheduler, early stopping | 15 | `src/mlp.py`, `src/training.py`, `configs/experiment.json`, `results/stage3/trials/` |
| 6 manuel + 6 otomatik HP deneyi | 20 | `configs/manual_candidates.json`, `configs/random_candidates.json`, `results/stage3/development_candidate_summary.csv` |
| Nested CV, Mean ± SD, seçim gerekçesi | 15 | `02_nested_cv.ipynb`, `src/nested_cv.py`, `results/stage3/outer_cv_results.csv`, `outer_cv_summary.csv`, `final_hyperparameters.json` |
| Bağımsız test, ROC/PR, bootstrap ve hata analizi | 10 | `03_final_test.ipynb`, `src/final_evaluation.py`, `results/test_*.csv`, `results/bootstrap_confidence_intervals.csv`, `figures/test_*.png` |
| Teknik rapor, şekiller, notebook, GitHub | 10 | `report.pdf`, `README.md`, `requirements.txt`, `figures/`, `scripts/generate_report_diagrams.py` |

## Denetim (6 Aralık 2026)

- Test protokolü ve test kilidi altındaki **37 dosyanın SHA256** değeri değişmemiştir: 14 Stage 3 girdisi, 12 Stage 4.1 nesnesi, 11 Stage 4.2 çıktısı.
- `python -m pytest -q`: **45 başarılı** (denetim ortamında; orijinal Mac deneylerinin yeniden eğitimi yapılmamıştır).
- PDF: **14 sayfa**, öğrencinin düzenlediği kapak korunmuştur.
- Rapor sayfa 6: **normalization vs. standardization açıklaması** eklenmiştir.
- Şekil 4 ve 5: **kodla üretilmiş** sürümler ve kaynak betiği bulunur.
- `configs/eda_hypotheses_draft.md` eski taslak olduğu için teslim ZIP'inden çıkarılmıştır; **nihai** `configs/eda_hypotheses.md` korunmuştur.
- Teslim ZIP'inde ham UCI CSV, sanal ortam, `.git/`, `__pycache__/` ve pytest önbelleği bulunmaz. Git kilidi kontrollerini yeniden çalıştırmak için depoyu klonlayın.

## Kilit / sürüm referansları

- GitHub: `https://github.com/hakanarik/yapay-sinir-aglari-midterm`
- Etiketsiz tahminleri ilk sabitleyen commit: `fc0e70b`
- Değerlendirme sonuçları commit'i: `9ffb5bd`
- Temel seed: `31426`; ana nihai MLP seed'i `31435`; eşik `0,50`.

**Not:** Bu belge, önceki deney veya kilitli sonuç dosyalarına müdahale edilmesini gerektirmez.
