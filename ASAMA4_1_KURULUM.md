# Aşama 4.1 — Etiketsiz tahmin kilidi

Bu paket **yalnızca Aşama 4.1** içindir. `03_final_test.ipynb` bu sürümde yalnızca tahmin ve eğitim meta-verisini okur; test metriklerini hesaplamaz.

## 0. Dosyaları ekleyin ve doğrulayın

- `src/final_models.py`, `src/stage4_cli.py`
- `tests/test_stage4.py`
- `03_final_test.ipynb`
- `ASAMA4_1_KURULUM.md`

Proje kökünde:

```bash
python -m pytest -q
python -m src.stage3_cli verify
```

Bu paket **9 yeni test** ekler; önceki 28 test mevcutsa **37 passed** beklenir.

## 1. Önce kaynak kodu ayrı commit ile dondurun

```bash
git add src/final_models.py src/stage4_cli.py tests/test_stage4.py 03_final_test.ipynb ASAMA4_1_KURULUM.md
git diff --cached --check
git commit -m "Add label-blind Stage 4.1 model locking implementation"
git push origin master
```

`configs/experiment.json`, `results/stage3/final_hyperparameters.json`, önceki seed ve split dosyalarını **değiştirmeyin**.

## 2. Etiketsiz aşamanın hazırlık ve eğitim komutları

```bash
python -m src.stage4_cli prepare
python -m src.stage4_cli fit
python -m src.stage4_cli verify
```

Üç M5 eğitimi: başlangıç ağırlık seed'leri **31435, 31436, 31437**. Early-stop monitor split seed'i **31434**, eğitim sırası seed'i **31429** olarak üçünde de sabittir. Eğitim toplamı development **3295**, fit yaklaşık **2801**, monitor yaklaşık **494**. Maksimum 150 epoch; early stopping patience=15, best weights restore. Ana model seed **31435**. Karar eşiği **0.50**.

Referanslar: Stage 3 ile aynı `DummyClassifier(most_frequent)` ve `LogisticRegression(max_iter=2000)`; standard scaler ve kat-içi dönüşümle yalnızca development üzerine fit edilir.

Üretilen kayıtlar:
- `results/test_predictions_locked.csv`: **etiketsiz** 824 test satırı, 3 MLP olasılığı/tahmini + iki referansın olasılığı/tahmini
- `results/stage4/models/`: 3 MLP state_dict, 3 preprocessor, 2 referans pipeline
- `results/stage4/`: 3 eğitim geçmişi, `phase1_plan.json`, `phase1_lock_manifest.json`

**Bu aşamada `average_precision_score`, ROC-AUC, confusion matrix, F1 veya test etiketlerini okuyan bir fonksiyon yoktur.**

## 3. Kilit commit'ini oluşturup GitHub'a gönderin

`03_final_test.ipynb` dosyasını çalıştırıp **kaydedin**. Notebook eğitim başlatmaz; metrik üretmez.

```bash
git add 03_final_test.ipynb results/test_predictions_locked.csv results/stage4/
git diff --cached --stat
git diff --cached --check
git commit -m "Lock label-blind independent test predictions and final models"
git push origin master
python -m src.stage4_cli lock-check
```

`lock-check` hem dosya hash'lerini hem de ayrı commit'in kaynak commit'inden sonra geldiğini ve Git uzak takip dalına ulaştığını denetler.

**`lock-check` başarılı olmadan Aşama 4.2'ye geçmeyin.**

## Akademik sınırlar

- M5 ve 0.50 eşik Stage 3 sonrasında değiştirilemez.
- Yalnızca development etiketleri kullanılır; test satırlarının `y` alanına erişim yoktur.
- Test kolonları **sadece özelliklerdir**; `duration` da yasaktır.
- Model ve dönüştürücüleri yalnızca kendi ürettiğiniz dosyalardan yükleyin (`joblib` pickle kullanır).
- Bu aşamanın test tahminleri bağımsız test başarısını **henüz kanıtlamaz**.
- Test etiketleri, metrikler ve bootstrap Aşama 4.2'de, ayrı kilit commit'i doğrulandıktan sonra çalıştırılacaktır.
