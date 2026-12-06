# EDA Sonrası Araştırma Hipotezleri ve Deney Protokolü

**Ders:** Yapay Sinir Ağları — Yüksek Lisans Ara Sınav Projesi  
**Veri seti:** UCI Bank Marketing, yalnızca `bank-additional.csv`  
**Temel seed:** `31426` (öğrenci numarasının son beş hanesi `29400` + `2026`)  
**Durum:** Nested CV öncesi sabitlenecek hipotez ve yöntem kararları  
**Kanıt kaynağı:** Gerçek veriyle çalıştırılmış `01_eda.ipynb`; yalnızca development kümesi

## 1. EDA'dan elde edilen gözlemler

Veri seti 4.119 gözlemden oluşmaktadır. Önceden belirlenmiş kurala göre `duration` çıkarılmış, `%80/%20` stratified bölünme sonunda **3.295 development** ve **824 bağımsız test** gözlemi ayrılmıştır. Aşağıdaki betimsel bulguların tümü yalnızca development kümesinden elde edilmiştir:

- Pozitif hedef sınıfı (`yes`): **361 / 3.295 = %10,96**; negatif sınıf (`no`): **2.934 / 3.295 = %89,04**. Dolayısıyla sınıf dengesizliği vardır; birincil seçim metriği **Average Precision (AP)** olacaktır. Accuracy tek başına yeterli değildir.
- `duration` çıkarıldıktan sonra **19 girdi değişkeni** kalmıştır: 9 sayısal, 10 kategorik.
- Sayısal değişkenlerin standart sapmaları arasındaki en büyük/küçük oranı yaklaşık **353,6**'dır. Bu gözlem, farklı ölçekleyicileri kontrollü karşılaştırmayı gerekçelendirir; tek başına herhangi bir ölçekleyicinin daha başarılı olacağını kanıtlamaz.
- Geliştirme verisinde gerçek `NaN` sayısı **0**'dır. Kategorik alanlarda toplam **986 adet `unknown` hücresi** vardır. Bunlar eksik sayılmak yerine ayrı kategoriler olarak korunacaktır.
- `pdays=999` **3.167 gelişim gözleminde** görülmektedir ve “önceden temas yok” anlamına gelen özel bir koddur; doğrudan aykırı değer gibi silinmeyecek veya kırpılmayacaktır.
- `previous` için IQR sıfırdır; IQR kuralı bu değişkende **473 gözlemi (%14,36)** işaretlemiştir. İşaretleme, bu gözlemlerin hatalı olduğu veya çıkarılması gerektiği anlamına gelmez.
- Veri setinde bütün alanları aynı olan **0 tekrar kayıt** saptanmıştır.

Bu bulgular **betimseldir**; model üstünlüğü veya nedensellik iddiası oluşturmaz.

## 2. Önceden tanımlanmış, sınanabilir hipotezler

### H1 — Ölçekleme yöntemi etkisi

**Hipotez:** `StandardScaler` ve `MinMaxScaler`, aynı MLP mimarisi ve eğitim ayarları altında farklı iç CV AP sonuçlarına ve yakınsama dinamiklerine yol açabilir.

**EDA gerekçesi:** Sayısal özelliklerin ölçekleri arasında belirgin fark vardır (standart sapma maksimum/minimum oranı ≈ 353,6). Bu durum, ölçekleme tercihini araştırmaya değer kılar.

**Kontrollü karşılaştırma:** **M1 ↔ M4**. Sadece scaler değişir (`StandardScaler` ↔ `MinMaxScaler`); diğer hiperparametreler aynıdır.

**Ölçütler:** Birincil iç CV ortalama AP; ikincil iç doğrulama kaybı, en iyi epoch ve eğitim süresi. Sonuç hangi yönde çıkarsa çıksın raporlanır.

### H2 — MLP mimari derinliği etkisi

**Hipotez:** Tek gizli katmanlı `(32,)` MLP ile iki gizli katmanlı `(64, 32)` MLP, aynı ön işleme ve eğitim ayarları altında farklı AP ve genelleme davranışları gösterebilir. Daha büyük ağın daha iyi olacağı varsayılmaz.

**EDA gerekçesi:** Veri, sayısal ve kategorik girdileri birlikte içerir; kategorik alanların kat-içi One-Hot kodlanması giriş uzayını genişletir. Mimari karmaşıklığının faydası ayrıca ölçülmelidir.

**Kontrollü karşılaştırma:** **M1 ↔ M5**. Sadece gizli katman yapısı değişir; öğrenilebilir parametre sayısı ayrıca raporlanır.

**Ölçütler:** İç CV ortalama AP, eğitim/izleme kayıpları, parametre sayısı ve eğitim süresi.

### H3 — Optimizer etkisi

**Hipotez:** AdamW, Adam ve SGD+Momentum, aynı mimari, ilk öğrenme oranı ve ön işleme altında farklı yakınsama hızları ve AP değerleri üretebilir.

**Bağlam:** Girdi türleri farklı ve pozitif sınıf azınlıktadır. **Bu EDA gözlemleri optimizer sıralamasını önceden göstermez**; hipotez deneysel olarak sınanacaktır.

**Kontrollü karşılaştırma:** **M1 ↔ M2 ↔ M3**. Optimizer dışında tüm ayarlar aynıdır; SGD+Momentum için momentum `0.9`'dur.

**Ölçütler:** İç CV ortalama AP, en iyi/durulan epoch, BCE yakınsaması ve çalışma süresi.

**Özel yorum:** Manuel aramada tüm optimizer'lar için aynı `LR=0.001` uygulanır. Bunun SGD için elverişsiz olabileceği açıkça raporlanır; otomatik aramada SGD için daha geniş LR aralığı yönerge uyarınca korunur.

### H4 — Learning-rate scheduler etkisi

**Hipotez:** `ReduceLROnPlateau` kullanımı, sabit öğrenme oranına kıyasla yakınsama dinamikleri ve AP üzerinde fark yaratabilir.

**Bağlam:** Eğitim ilerledikçe öğrenme oranını düşürmenin yarar sağlayıp sağlamadığı, EDA ile değil eğitim eğrileriyle ölçülmelidir.

**Kontrollü karşılaştırma:** **M1 ↔ M6**. Yalnızca scheduler açık/kapalı durumu değişir; **early stopping her ikisinde de aktiftir**.

**Ölçütler:** İç CV ortalama AP, epoch bazında öğrenme oranı, izleme BCE kaybı, en iyi epoch ve süre.

### H5 — Manuel ve otomatik hiperparametre araması

**Hipotez:** Altışar adaydan oluşan eşit arama bütçesinde, önceden sabitlenmiş Random Search ve manuel arama farklı konfigürasyonlar seçebilir ve farklı dış CV AP sonuçları üretebilir; otomatik aramanın üstünlüğü garanti değildir.

**Gerekçe:** İlk dört hipotez tek faktörlü etkileri incelerken, otomatik arama çoklu hiperparametre kombinasyonlarını araştırır. Bu hipotez EDA'nın doğrudan bir istatistiksel bulgusu değil, **arama stratejileri hakkındaki ek araştırma sorusudur**.

**Karşılaştırma:** **M1–M6** ile **R1–R6** ayrı arama prosedürleridir. Her optimizer için otomatik tarafta tam iki aday vardır. Bütün R adayları dış CV başlamadan önce üretilip sabitlenir.

**Ölçütler:** Her dış kat için AP, üç dış kat için örnek **Mean ± SD (n=3)**, ayrıca eğitim süreleri. Üç katın SD'si güven aralığı gibi yorumlanmaz. Nihai konfigürasyon/arama yöntemi seçimi, dış CV skorları üzerinden değil, tüm development üzerinde tekrar yapılan inner CV ortalama AP üzerinden yapılır.

## 3. Deneylerden önce dondurulacak yöntem kararları

1. **Test izolasyonu:** Bağımsız test kümesi EDA, ön işleme fit, hiperparametre seçimi, epoch seçimi veya eşik optimizasyonunda kullanılmaz. Bağımsız test etiketleri ancak tahminler ayrı Git commit ile kilitlendikten sonra değerlendirilir.
2. **Veri kapsamı:** Sadece `bank-additional.csv`; `duration` çıkarılmış; `y: yes=1, no=0`.
3. **Kategorik bilinmeyenler:** `unknown` ayrı kategori tutulur, otomatik `NaN` olarak ele alınmaz. Gerçek eksikler ileride oluşursa imputation yalnızca ilgili eğitim fit alt kümesinde öğrenilir.
4. **Ön işleme:** Her fold için encoder, imputer, scaler ve varsa clipping eşikleri **yalnızca o modelin ağırlık eğitimi için ayrılan fit alt kümesinde** öğrenilir. Monitor, inner validation, outer evaluation ve test üzerinde yalnızca `transform` uygulanır.
5. **Özel kodlar:** `pdays=999` semantik olarak korunur; clipping açıksa `pdays` kırpılacak sütunlardan hariç tutulur. Diğer aykırı değerler gerekçesiz silinmez.
6. **Manuel adaylar:** M1–M6 yönergede tanımlandığı gibi, `clipping=kapalı`; ortak `batch_size=64`, `dropout=0`, `activation=ReLU`, `weight_decay=1e-4`, `early_stopping=aktif`.
7. **Otomatik adaylar:** R1–R6 yönergede tanımlı arama uzayında ve optimizer başına iki adayla, sabit seed kullanılarak **nested CV başlamadan** kaydedilir. Clipping açıksa yüzdelik eşikler de deney konfigürasyonunda önceden sabitlenir; bunlar dış skorlarla değiştirilmez.
8. **Eğitim ve değerlendirme ayrımı:** Inner train içinden ayrılan stratified `%15` izleme kümesinin **BCE kaybı**, erken durdurma ve (varsa) scheduler için kullanılır; **inner CV validation AP** aday seçiminde kullanılır.
9. **CV protokolü:** `outer=3`, `inner=3` kat; birincil metrik AP; en fazla `150` epoch; early stopping `patience=15`; scheduler açıksa `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)`.
10. **Sınıflandırma eşiği:** Başlangıç ve ana raporlama için `0.50`; test verisine bakılarak eşik değiştirilmez.
11. **Raporlama:** Bütün adayların sonuçları korunur; sadece iyileşenler seçilerek anlatılmaz. Hedef, iyileşme iddiasını zorlamak değil, arama yönteminin etkisini gerçek sonuçlarla sınamaktır.

## 4. Sınama ve raporlama ilkeleri

- M1–M6'nın hipotez karşılaştırmaları, aynı inner fold bölünmelerinde ve aynı eğitim kuralları altında yapılır.
- AP'deki farklar görüldükten sonra önceden sabitlenmiş adaylar, hipotezler veya arama uzayı değiştirilmez.
- Optimizer etkisi, mimari farkı, ölçekleme ve scheduler etkisi için yalnızca performans değil eğitim süresi ve yakınsama davranışı da yorumlanır.
- Hipotezlerin desteklenmemesi de geçerli bir bilimsel sonuçtur; uydurma iyileşme veya sonradan test verisine göre seçim yapılmaz.

**Dondurma koşulu:** Bu dosya ve `configs/experiment.json` içindeki eşleşen ön işleme/seed kararları gözden geçirildikten, R1–R6 adayları üretilip kaydedildikten sonra ilk nested CV deneyi başlatılır. Hipotezler ve konfigürasyonlar başlamadan önce Git commit ile sabitlenir.
