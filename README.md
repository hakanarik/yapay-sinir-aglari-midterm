# Yapay Sinir Ağları — Yüksek Lisans Ara Sınav Projesi

**Konu:** UCI Bank Marketing verisinde PyTorch MLP ile ikili sınıflandırma, ön işleme, hiperparametre optimizasyonu ve 3×3 nested cross-validation.

**Öğrenci numarası:** 264329400 · **Temel seed:** 31426  
**Kod ve sürüm kayıtları:** <https://github.com/hakanarik/yapay-sinir-aglari-midterm>  
**Durum:** Deneyler, bağımsız test değerlendirmesi ve Türkçe bilimsel rapor **tamamlandı**. Bu depo/teslim paketindeki metrikler gerçek ve önceden sabitlenmiş deneylerin çıktılarıdır.

## 1. Araştırmanın kapsamı ve temel bulgu

- Veri seti: yalnızca `bank-additional.csv`, **4.119 gözlem**. `duration` öngörü sırasında bilinmediğinden kullanılmaz; 19 girdi değişkeni vardır. `pdays=999` özel anlamıyla korunur; `unknown` bağımsız kategoridir.
- Stratified veri ayrımı: **3.295 development (%80)** ve **824 independent test (%20)**.
- Manuel M1–M6 ve otomatik R1–R6: **6'şar aday**, aynı 3 outer × 3 inner katları ve aynı **Average Precision (AP)** seçim metriği.
- Temel deneyler: **108 inner-CV eğitim + 6 dış-kat refit + 36 development iç-CV eğitim = 150 MLP eğitimi**; üç nihai başlangıç seed'i ayrıca eğitilmiştir.
- Tüm development iç CV'sinde **M5 (AdamW, 64–32)** AP **0,44898** ile M1'in **0,43668** skorunun üstündedir. Dış CV'de **manuel arama prosedürünün** ortalama AP'si **0,46565 ± 0,02045**'tir; bu değer tek başına M5'in dış CV sonucu değildir.
- Önceden seçilmiş ana nihai MLP'nin (seed 31435) bağımsız test AP'si **0,33677**, ROC-AUC'si **0,70356** ve F1'i **0,22609**'dur. Aynı bağımsız testte Logistic Regression AP **0,35541** üretmiştir. Test sonuçlarına bakarak model, seed veya eşik değiştirilmemiştir.

Sonuçların ayrıntılı tartışması **`report.pdf`** dosyasında; bütün sayısal kanıtlar `results/` ve `figures/` altındadır.

## 2. Resmî veri ve yerel kurulum

- UCI kaynağı: <https://archive.ics.uci.edu/dataset/222/bank+marketing>
- DOI: <https://doi.org/10.24432/C5K306>
- Ham dosya: **`bank-additional.csv`**, `bank-additional-full.csv` ile birleştirilmez.
- Ham veri ve sanal ortam (`data/*.csv`, `.venv/`) teslim ZIP'inde bulunmaz. Veriyi UCI'nin küçük sürüm arşivinden alıp **`data/bank-additional.csv`** konumuna koyun. EDA notebook'u dosya yoksa resmî kaynaktan indirmeyi de dener.

**Tavsiye edilen kullanım:** Git geçmişi ve kilit kontrolleri gerektiğinden ZIP'i açıp tek başına `03_final_test.ipynb` çalıştırmak yerine, erişim izinleriniz doğrultusunda resmî depoyu klonlayın:

```bash
git clone https://github.com/hakanarik/yapay-sinir-aglari-midterm.git
cd yapay-sinir-aglari-midterm
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Not: Teslim ZIP'i **inceleme için bütün kaydedilmiş sonuçları** içerir, ancak Git'in `.git/` geçmişini içermez; `lock-check` ve değerlendirme kapısı geçmişi doğruladığı için ZIP'te doğrudan çalışmaz. Yerel kod deposunda mevcut, erişilebilir `origin/master` ve kilit commit'i bulunmalıdır. Değiştirilmiş ham veri veya kayıp Git geçmişi bu kontrolleri haklı olarak durdurur.

## 3. Notebook'lar ve güvenli çalıştırma sırası

| Dosya | Rolü | Yeniden çalıştırmada dikkat |
|---|---|---|
| `01_eda.ipynb` | Yalnızca development üzerinde EDA, grafikler ve tanımlayıcı tablolar | Orijinal küçük UCI CSV ve sabit split kullanılır; bağımsız test ile EDA yapılmaz |
| `02_nested_cv.ipynb` | 12 aday, nested CV sonuçları ve karşılaştırma grafiği | `RUN_FULL_FROM_NOTEBOOK = False` tutulursa **kayıtlı sonuçlar okunur**; 150 eğitim yeniden başlamaz |
| `03_final_test.ipynb` | Kilitli test metrikleri, 3 seed, bootstrap ve grafiklerin sunumu | Çalıştırmak için Git geçmişi, ham veri ve doğrulanmış kilit gerekir; yeni model eğitimi içermez |

İnceleme için notebook'ların ZIP'te **kaydedilmiş hücre çıktıları** zaten bulunur. Jupyter açmak için `jupyter lab` çalıştırın; proje kökünü çalışma dizini olarak koruyun.

**İsteğe bağlı tanısal notebook:** `02_training_pilot.ipynb` kısa M1 eğitim kontrolüdür; rapordaki nihai M5 veya nested CV skoru değildir. Asgari teslim için zorunlu değildir; GitHub deposunda ayrıca mevcuttur.

## 4. Doğrulama ve deney komutları

Mevcut sonuçları doğrulamak (test sonuçlarına göre yeni seçim yapmak için değil):

```bash
python -m pytest -q                          # Bu teslimde 45 test beklenir
python -m src.stage3_cli verify             # 3×3 CV protokolü ve girdilerin hash'leri
python -m src.stage4_cli lock-check         # Etiketsiz tahmin/model kilidi + upstream
python -m src.stage4_evaluation_cli verify  # Nihai değerlendirme çıktı bütünlüğü
```

Orijinal deney dizisini belgeleyen komutlar:

```bash
python -m src.stage3_cli prepare
python -m src.stage3_cli verify
python -m src.stage3_cli smoke  # Tanısal; akademik CV sonucu değildir
# Orijinal protokol commit edildikten sonra bir kez:
python -m src.stage3_cli run
# Ardından: src.stage4_cli prepare / fit / verify, ayrı Git kilit commit'i,
# src.stage4_evaluation_cli check / evaluate / verify
```

**Uyarı:** `run`, `fit` ve `evaluate` deneysel aşamaların kayıtlı yürütme sırasını gösterir; tamamlanmış teslimde yeniden model seçimi veya test ayarlaması yapılmamalıdır. Yeni bağımsız çalışma yalnızca yeni, açıkça ayrılmış deney olarak yürütülmelidir.

## 5. Veri sızıntısı kontrolü, commit ve seed politikası

- EDA ve seçim yalnızca development kümesinde yapılır. Ön işleme parametreleri her inner fold'un MLP **fit** alt kümesinde öğrenilir; monitor (%15) yalnızca BCE loss üzerinden early stopping/scheduler içindir; **inner validation AP** aday seçimi içindir; outer evaluation yalnızca ölçüm yapar.
- Dış değerlendirme sonuçları nihai aday seçimine kullanılmaz. Nihai M5 tüm development üzerindeki ayrı inner CV'de seçilmiştir.
- Üç nihai ağırlık seed'i **31435 / 31436 / 31437**; **birincil seed 31435**, karar eşiği **0,50** olarak önceden belirlenmiştir.
- **Kaynak kod commit'i:** `07a0187` · **etiketsiz tahminlerin ilk kilit commit'i:** `fc0e70b` · **değerlendirme kodu:** `49e86ea` · **test sonuçları:** `9ffb5bd`.
- Etiket içermeyen `results/test_predictions_locked.csv` ve eğitilmiş ağırlıklar, test metrikleri hesaplanmadan önce ayrı commit'te sabitlenmiştir. `results/stage4/evaluation_manifest.json` ilk kilit commit'ini `fc0e70b` olarak kayıtlı tutar.
- `results/stage3/protocol_lock.json`, `results/stage4/phase1_lock_manifest.json` ve `results/stage4/evaluation_manifest.json` SHA256 kaydı taşır. Bunların kapsamındaki model, tahmin, kod ve deney sonucu dosyaları rapor düzenlemesi için değiştirilmemiştir.

Alt seed'ler, `configs/experiment.json` içinde kayıtlıdır: Python 31427; NumPy 31428; PyTorch 31429; split 31430; outer CV 31431; inner CV 31432; Random Search 31433; monitor 31434; bootstrap 31438.

## 6. Ortam ve kitaplık sürümleri

Orijinal çalışmada **`results/stage1_environment.json`** ve **`results/stage3/environment.json`** dosyalarında kayıtlı sürümler:

| Bileşen | Kaydedilmiş sürüm |
|---|---|
| Python | **3.14.6** |
| İşletim sistemi | macOS 27.2.1, arm64 |
| PyTorch | **2.15.0** |
| NumPy | **2.5.5** |
| pandas | **2.3.3** |
| scikit-learn | **1.9.1** |
| Matplotlib | **3.11.2** |
| requests | **2.34.2** |
| nbformat | **5.11.1** |
| Stage 3 CPU thread | **1** |

`requirements.txt` uyumlu sürüm aralıklarını tanımlar; **tam paket çözümünün kilidi değildir**. JupyterLab/pytest'in kesin sürümleri deney ortamı JSON'larında bulunmadığı için tahmin edilmemiştir. Daha fazla ayrıntı: [`docs/experiment_environment.md`](docs/experiment_environment.md). Aynı seed, farklı donanım, BLAS/CUDA/MPS veya kütüphane sürümünde bit düzeyinde eşitliği tek başına garanti etmez.

## 7. Proje dosyaları ve rapor şekillerinin üretimi

- `configs/`: Önceden sabitlenmiş hipotezler, M1–M6, R1–R6 ve deney ayarları.
- `src/`: Veri, fold-local preprocessing, MLP, optimizer, nested CV, referans modeller, final model eğitimi ve kilitli değerlendirme.
- `tests/`: Veri izolasyonu, model eğitim davranışı, arama ve test kilidi için otomatik kontroller.
- `results/`: EDA istatistikleri, 150 eğitim geçmişi, dış CV, nihai parametreler, kilitli tahminler, bootstrap, confusion matrix, üç seed ve hata analizi.
- `figures/`: Raporun tüm sayısal grafikleri ve kodla çizilen iki metodolojik şema.
- `report.pdf`: Türkçe bilimsel teknik rapor; 12 sayfa ana metin + kapak + kaynakça.

Raporun **Şekil 4 (nested CV akışı)** ve **Şekil 5 (M5 mimarisi)** dosyaları, aşağıdaki açık ve tekrar çalıştırılabilir kodla oluşturulmuştur:

```bash
python scripts/generate_report_diagrams.py
```

Çıktılar `figures/report_nested_cv_flow.png` ve `figures/report_mlp_architecture.png`'dir; raporun ilgili şekilleri bunlardan üretilmiştir. Kalan EDA ve sonuç grafikleri ilgili notebook'lar ile `src/final_evaluation.py` içinde kodla üretilmiştir. Sayısal çıktı değerleri elle değiştirilmemiştir.

## 8. Akademik sınırlamalar

Bağımsız testte ana model M5, Logistic Regression'a üstünlük gösterememiştir. Geliştirme iç CV'sindeki M5–M1 AP farkı **0,01230**, bağımsız testte M1 değerlendirilmediği için **M5'in testte M1'i geçtiğini kanıtlamaz**. Outer CV'deki 3 katın örnek standart sapması güven aralığı değildir. Pozitif sınıf düşüktür (90/824 test örneği); bootstrap aralıkları bu belirsizliği yansıtır. Yeni model/seed/eşik seçimi yapılmamıştır.
