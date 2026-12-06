# Aşama 4.2 — Bağımsız Test Değerlendirmesi

**Ön koşul:** Aşama 4.1 kilit commit'i GitHub'a gönderilmiş, `python -m src.stage4_cli lock-check` başarılı olmalıdır. Senin Git kilit commit'in: `fc0e70b` (önceki terminal çıktısı). Kaynak modeller, ön işleme ve `results/test_predictions_locked.csv` **değiştirilmeyecek**.

## 1. Dosyaları ekle ve Git'te sabitle

ZIP içindeki `src/`, `tests/` dosyalarını projeye ekle; `03_final_test.ipynb` dosyasını yeni sürümüyle değiştir; `ASAMA4_2_KURULUM.md` dosyasını ana dizine kopyala.

```bash
python -m pytest -q

git add src/final_evaluation.py src/stage4_evaluation_cli.py
git add tests/test_stage4_evaluation.py 03_final_test.ipynb ASAMA4_2_KURULUM.md
git diff --cached --check
git diff --cached --stat
git commit -m "Add locked Stage 4.2 evaluation implementation"
git push origin master
python -m src.stage4_cli lock-check
```

**Not:** `03_final_test.ipynb` üzerinde yaptığımız düzenleme, commit edilene kadar Aşama 4.1 `lock-check` kontrolünün durmasına neden olur. **Bu normaldir.** Test kilit dosyalarını değil, yalnızca notebook'un sonuç görüntüleme bölümünü değiştirdik. Bu yüzden `lock-check` komutunu yukarıdaki gibi **kaynak kodu commit edip GitHub'a gönderdikten sonra** çalıştır. Test etiketlerini commit/push tamamlanmadan açma.

## 2. Kilidi yeniden doğrula — test y henüz okunmaz

```bash
python -m src.stage4_evaluation_cli check
```

Çıktıda `EVALUATION GATE PASSED — LOCKED PREDICTIONS VERIFIED` görmelisin. Eğer hata varsa değerlendirmeyi çalıştırma; kilit veya kaynak/protokol tutarlılığına bak.

## 3. Bağımsız testi **bir kez** değerlendir

```bash
python -m src.stage4_evaluation_cli evaluate
python -m src.stage4_evaluation_cli verify
```

Bu aşamada ilk kez `bank-additional.csv` içindeki **yalnızca test satırlarının y etiketleri** açılır. Kilitli tahmin CSV'si **yalnızca okunur**, değiştirilmez; eşik hep 0.50'dir. Aynı komutu tekrarlamak mevcut sonuçları doğrular, yeniden hesaplamaz. Kısmi çıktı durumunda güvenli biçimde durur.

## 4. Notebook'ta sonuçları göster

`03_final_test.ipynb` → **Kernel → Restart & Run All** → Kaydet. Notebook bağımsız testi yeniden hesaplamaz; sonuç CSV/PNG dosyalarını okur.

## 5. Sonuçları GitHub'a gönder

```bash
git add results/test_metrics.csv results/seed_stability_results.csv results/seed_stability_summary.csv
git add results/bootstrap_confidence_intervals.csv results/test_confusion_matrices.csv
git add results/test_error_analysis.csv results/test_error_cases.csv
git add results/stage4/evaluation_manifest.json figures/test_*.png 03_final_test.ipynb
git diff --cached --stat
git diff --cached --check
git commit -m "Record locked independent test evaluation and bootstrap analysis"
git push origin master
git status --short
```

## Üretilecek sonuçlar

- `results/test_metrics.csv`: üç MLP seed'i + LogisticRegression + DummyClassifier (AP, ROC-AUC, Accuracy, Precision, Sensitivity, Specificity, F1, Balanced Accuracy)
- `results/seed_stability_results.csv`: üç seed'in ayrı sonuçları
- `results/seed_stability_summary.csv`: üç seed için Mean ± **örnek SD** (güven aralığı değildir)
- `results/bootstrap_confidence_intervals.csv`: birincil **31435** seed'i için 2.000 geçerli tekrarlı %95 yüzdelik CI (AP/ROC-AUC/F1)
- `results/test_confusion_matrices.csv`, `results/test_error_analysis.csv`, `results/test_error_cases.csv`: confusion ve FP/FN betimsel hata analizi
- `figures/test_*.png`: iki confusion matrix, ROC, PR eğrisi ve seed AP karşılaştırması
- `results/stage4/evaluation_manifest.json`: ilk kilit SHA'sı ve bütün sonuçların SHA256 değerleri

## Akademik uyarılar

- Sonuçlara bakarak **yeni model seçimi, seed değişimi veya threshold optimizasyonu yasaktır**.
- AP = `average_precision_score`; trapez PR-AUC ile eşdeğer diye yazılmaz.
- Bootstrap örnekleri aynı test tahminleri ile etiketlerin eşleşmiş satırlarından alınır; model **yeniden eğitilmez**.
- ROC ve PR eğrilerinde yalnızca önceden kilitlenen MLP (seed 31435) ve LogisticRegression ana karşılaştırmada yer alır.
- Bazı test gözlemlerinin yanlış sınıflandırılmasının nedenlerini yalnızca kanıt destekliyorsa belirt; nedensellik iddiası üretme.
