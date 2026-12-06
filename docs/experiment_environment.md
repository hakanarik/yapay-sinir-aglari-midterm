# Deney ortamı ve tekrarlanabilirlik kaydı

Bu dosyadaki sürümler **gerçek deney çıktılarındaki JSON kayıtlarından** aktarılmıştır; şu anda kullanılan başka bir bilgisayarın yazılım sürümleri olarak yorumlanmaz.

## Kaynak kayıtlar

1. `results/stage1_environment.json` — Python, işletim sistemi, paket sürümleri ve seed politikası.
2. `results/stage3/environment.json` — nested CV çalıştırma ortamı ve CPU thread sayısı.
3. `configs/experiment.json` — sabit seed'ler, veri bölünmesi, optimizer, scheduler ve model seçim kararları.
4. `results/stage3/protocol_lock.json` — temel deney girdilerinin SHA256 bütünlük kayıtları.

## Sürüm kaydı

| Bileşen | Kaydedilmiş değer |
|---|---|
| Python | 3.14.6 |
| İşletim sistemi/platform | macOS-27.2.1-arm64-arm-64bit-Mach-O |
| numpy | 2.5.5 |
| pandas | 2.3.3 |
| matplotlib | 3.11.2 |
| scikit-learn | 1.9.1 |
| requests | 2.34.2 |
| torch | 2.15.0 |
| nbformat | 5.11.1 |
| Nested CV CPU threads | 1 |

**Kaydedilmeyen paket sürümleri:** JupyterLab ve pytest için kesin sürüm bilgisi bu JSON kayıtlarında yer almamaktadır. Bu yüzden tahmin edilerek sabitlenmemiştir. `requirements.txt` aralık tanımlar; bu belge tam bir `pip freeze` yerine geçmez.

## Reprodüksiyon kapsamı

- Temel seed: **31426**; `configs/experiment.json` içindeki alt seed'ler deney başlamadan önce belirlenmiştir.
- CV katlarının ortak kullanımı, model ve değerlendirme kodu, kilitli tahminler ve sonuç tabloları commit + SHA256 ile takip edilir.
- ZIP içinde Git metadata (`.git/`) bulunmaz; bu nedenle Git kilidiyle çalışan değerlendirme kontrolleri için GitHub'dan **klonlama** gereklidir.
- Önceden hesaplanmış test metrikleri, tekrar test üzerinde hiperparametre/eşik seçimi yapılmasına izin vermez.
- Aynı seed ile farklı platformda bit düzeyinde eşitlik garanti değildir; raporlanan sayısal değerler kayıtlı orijinal çalışmaya aittir.

## Yeni bir deneye ilişkin sürüm kaydı

Yeni bir deney yapılırsa kayıtlı protokol ve sonuçlar değiştirilmeden, yeni bir commit'te ek çevre dökümü alınabilir:

```bash
python --version
python -m pip freeze > requirements-local-lock.txt
python -m pytest -q
```

`requirements-local-lock.txt` komutunu **orijinal deney ortamı dışında** çalıştırmak, eski deneyin bağımlılıklarını geriye dönük kanıtlamaz; yalnızca o anda çalışan ortamı belgeler.
