# Aşama 3 — Nested CV ve Random Search

Bu paket **mevcut projeye eklenecek** dosyalardan oluşur; Aşama 1/2 kaynaklarını değiştirmez.

## Önemli: deney protokolünü kilitle

Bu çalışma 3 outer × 3 inner × 12 aday = 108 iç kat MLP eğitimi,
6 outer refit ve tüm development üzerinde 36 nihai iç CV eğitimi içerir.
Bunların hiçbiri bağımsız test verisini kullanmaz. Ek referans model eğitimleri ayrı kaydedilir.

1. ZIP içindeki `src/`, `tests/`, `configs/`, `02_nested_cv.ipynb` ve bu kılavuzu proje köküne birleştir.
2. `python -m pytest -q` çalıştır. Mevcut 20 + yeni 8 test = **28 passed** beklenir.
3. `python -m src.stage3_cli prepare` çalıştır. Bu işlem R1–R6'yı sabit seed **31433** ile üretir ve `results/stage3/protocol_lock.json` dosyasını yazar. Önceden üretildiyse hiçbir şeyi sessizce değiştirmez.
4. `python -m src.stage3_cli verify` ve `python -m src.stage3_cli smoke` çalıştır. Smoke gerçek development'ın küçük bir alt kümesinde iki adet **2 epoch tanısal eğitim** yapar; sonuçlar araştırma sonucu olarak raporlanamaz.
5. Oluşan `configs/random_candidates.json` ve `results/stage3/protocol_lock.json` dâhil kod ve konfigürasyonları Git commit'e al. `configs/eda_hypotheses.md` hâlihazırda sabit olmalı.
6. `git status --short` kontrol et; hipotezleri veya konfigürasyonu artık değiştirme.
7. **Tam CV yalnızca bu commit'ten sonra:** `python -m src.stage3_cli run`.
8. `02_nested_cv.ipynb` ile koşulları ve sonuçları görüntüle; notebook'ta ağır eğitim varsayılan olarak kapalıdır.

## Önemli çıktılar

- `results/stage3/inner_trial_results.csv`: dış kat içindeki 108 eğitim (her aday ve inner fold)
- `results/stage3/inner_candidate_summary.csv`: adayların iç CV mean AP/SD/süre/epoch özetleri
- `results/stage3/outer_cv_results.csv`: 3 outer × (manuel, random, Dummy, LogisticRegression)
- `results/stage3/outer_cv_summary.csv`: yöntem başına 3 outer üzerinden Mean ± örnek SD
- `results/stage3/development_inner_cv_results.csv`: nihai seçim için 36 iç CV eğitimi
- `results/stage3/development_candidate_summary.csv`: tam development arama özetleri
- `results/stage3/final_hyperparameters.json`: nihai konfigürasyon (test değerlendirmesi değil)
- `results/stage3/trials/`: her eğitim için tamamlandı/checkpoint JSON ve epoch CSV

İşlem yarıda kesilirse `python -m src.stage3_cli run` yeniden çalıştırılabilir;
fingerprint'i uyuşan tamamlanmış eğitimler cache'den alınır. Kod veya
konfigürasyon değişirse sistem eski sonuçları yeni deneyle birleştirmeyi reddeder.

**Model seçim kuralı:** Inner CV AP ortalaması en yüksek aday. Eşitlikte aday ID'si;
manuel/otomatik yöntem arasında tam eşitlikte manuel. Outer sonuçlar üzerinden
aday veya yöntem değiştirilmez. `AP` trapez PR-AUC değildir.

**Test koruması:** `src.data.get_development_data` yalnızca development satırlarını
sağlar. Stage 3 test etiketlerini model seçimi veya eğitimde kullanmaz.

**Cihaz:** CPU seçimi ve tek torch thread, tekrarlanabilirlik/çalışma koşullarını
sabitler. Özellikle macOS/MPS üzerinde deney sonuçları CPU ile karşılaştırılmalı;
MPS'ye otomatik geçilmez.
