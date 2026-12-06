# EDA Sonrası Dondurulacak Hipotez Taslağı

Bu dosya henüz **EDA sonucu** değildir. `01_eda.ipynb` gerçek veri ile çalıştırıldığında yalnızca development bulguları kullanılarak gerekçeler tamamlanmalı ve nested CV **başlamadan önce** commit edilmelidir.

- **H1 (ölçekleme):** Sayısal özelliklerin ölçek farkları StandardScaler ve MinMaxScaler kullanılan MLP'lerin AP/öğrenme dinamiklerinde farklılaşmaya neden olabilir. Kontrol: M1–M4.
- **H2 (mimari):** Birden fazla gizli katman, kategorik kodlama sonrası oluşan gösterimlerde, tek gizli katmandan farklı AP üretebilir; iyileşme garanti değildir. Kontrol: M1–M5.
- **H3 (optimizer):** AdamW, Adam ve SGD+Momentum sabit mimari ve LR ile farklı yakınsama ve AP sonuçları verebilir. Kontrol: M1–M2–M3.
- **H4 (scheduler):** ReduceLROnPlateau'nun kullanılması yakınsama süresi ve AP'yi etkileyebilir. Kontrol: M1–M6.
- **H5 (arama yöntemi):** Eşit altı aday bütçesiyle rastgele arama, manuel aramadan daha yüksek veya daha düşük dış CV AP sonucu üretebilir. Dış CV sonuçlarına göre adaylar değiştirilmez.

**Dikkat:** Gözlenen development ilişkileri üzerinde supervised özellik seçimi veya imputation yöntemi optimizasyonu yapılacaksa iç CV kapsamına alınmalıdır. Bağımsız test gözlemlerine bakılarak hiçbir hipotez veya hiperparametre değiştirilmez.
