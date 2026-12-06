# Yapay Sinir Ağları — Yüksek Lisans Ara Sınav Projesi

**Kapsam:** UCI Bank Marketing, PyTorch MLP, 6 manuel + 6 otomatik hiperparametre konfigürasyonu, 3×3 Nested CV, kilitli bağımsız test.

> **Durum:** Aşama 1 hazır: veri protokolü, deterministik bölünme, development-only EDA ve protokol testleri. Eğitim/son test notebook'ları henüz geliştirilmedi; gerçek deney veya başarı sonucu iddia edilmemektedir.

## Veri

- Resmî kaynak: <https://archive.ics.uci.edu/dataset/222/bank+marketing>
- DOI: <https://doi.org/10.24432/C5K306>
- **Yalnızca `bank-additional.csv`**, 4.119 satır; `bank-additional-full.csv` kullanılamaz.
- `duration` tüm modellerden çıkarılır. `pdays=999` özel anlamlıdır.
- UCI ZIP indirme kaynağı: <https://archive.ics.uci.edu/static/public/222/bank+marketing.zip>

### Çalıştırma

Python 3.10+ ile depo kökünde:

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
jupyter lab
```

Sonra **`01_eda.ipynb`** dosyasını açıp `Run All` çalıştırın.

Notebook, ham CSV bulunmuyorsa resmî UCI arşivinden sadece küçük sürümü indirmeyi dener. İnternet kısıtlıysa [UCI sayfasından](https://archive.ics.uci.edu/dataset/222/bank+marketing) `bank-additional.zip` arşivini indirip içindeki `bank-additional.csv` dosyasını `data/` içine çıkarın. `ucimlrepo.fetch_ucirepo(id=222)` **kullanılmıyor**, çünkü ödev belirli CSV sürümünü şart koşuyor.

**Google Colab:** Proje GitHub'a yüklendikten sonra depoyu Colab ortamına `git clone` ile alın, `cd` ile proje köküne geçin, gerekli paketleri kurun ve notebook'u açın. `/content` altında rastgele çalışma dizininde notebook'u açmak import hatasına yol açabilir.

## Deterministik seed politikası

Temel seed = `öğrenci numarasının son 5 hanesi (29400) + 2026 = 31426`.
Alt seed'ler `base_seed + sabit offset` ile türetilir, `configs/experiment.json` içinde dondurulmuştur:

| Amaç | Seed |
| --- | ---: |
| Python / NumPy / PyTorch | 31427 / 31428 / 31429 |
| Development/test split | 31430 |
| Outer CV / Inner CV | 31431 / 31432 |
| Random Search | 31433 |
| Early stopping ayırımı | 31434 |
| Nihai ağırlık başlangıçları | 31435 / 31436 / 31437 |
| Bootstrap | 31438 |

Kütüphane/donanım sürümleri `results/stage1_environment.json` dosyasına kaydedilir. Tam tekrarlanabilirlik için gerçek deney ortamındaki paket sürümleri ayrıca `pip freeze` ile sabitlenecektir.

## Veri sızıntısı önlemleri

1. Ham veri formatı `(4119, 21)` ve tam kolon isimleri doğrulanır.
2. Tekrarlanan birebir kayıt varsa yeni split oluşturma işlemi durur; satırlar keyfî silinmez.
3. Stratified %80/%20 bölünme **yalnızca bir kez** oluşturulup `results/dataset_split.csv` ve SHA256 manifestiyle sabitlenir.
4. `dataset_split.csv` satır düzeyinde `y` veya test etiketlerini **içermez**. `split_summary.csv` sınıf oranlarını yalnızca toplu biçimde tutar.
5. `01_eda.ipynb` yalnızca development özelliklerine/etiketlerine erişir. Bağımsız test EDA'ya sokulmaz.
6. EDA'da scaler/imputer fit edilmez. Nested CV aşamasında sadece ilgili **fit alt kümesinde** fit edilecektir.
7. EDA'da görülen hedef-özellik ilişkileri, tüm development üzerinde superviseli özellik seçimine dönüştürülmez.
8. `unknown` şimdilik ayrı kategori olarak tutulur. Test veya outer eval skorları kullanılarak politika değiştirilemez.

## Aşama 1 dosyaları

- `01_eda.ipynb`: EDA tabloları ve grafiklerinin üretimi.
- `src/data.py`: İndirme, şema ve kopya kontrolü, split, yalnızca development çıkışı.
- `configs/experiment.json`: Dondurulmuş seed ve metodolojik kurallar.
- `tests/test_protocol.py`: Gerçek dataset gerektirmeyen sentetik unit testler (sentetik veri **raporda kullanılmaz**).
- `results/`: Split ve EDA CSV/JSON dosyaları notebook çalıştırıldığında oluşur.
- `figures/`: EDA görselleri notebook çalıştırıldığında oluşur.

## Gelecek aşamalar

`src/preprocessing.py`, `src/mlp.py`, `src/training.py`, `src/nested_cv.py`, `src/metrics.py`, `02_nested_cv.ipynb`, `03_final_test.ipynb` ve `report.pdf` daha sonraki aşamalarda yapılacak. **Henüz mevcut değildir**; bunlar tamamlanmış gibi sunulmaz.

**Test kilidi:** Nihai model ve etiket içermeyen test tahminleri ayrı Git commit ile kaydedildikten sonra test etiketleriyle metrik hesaplanmalıdır. Bu aşamada test skorları hesaplanmaz.
