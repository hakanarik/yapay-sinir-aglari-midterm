# Aşama 2 — Kendi projenize ekleme ve kontrol listesi

Bu paket, **Aşama 2** için yeniden kullanılabilir ön işleme ve PyTorch eğitim motorunu içerir. Aşama 1 notebook'unu/split'ini değiştirmez. Base seed **31426**.

## Nasıl uygulanır?

1. **Mevcut proje klasörünün bir yedeğini alın** veya Git ile mevcut değişiklikleri commit edin.
2. `Yapay_Sinir_Aglari_Asama2_Ek_Dosyalar.zip` içindeki klasör yapısını **mevcut projenizin köküne** çıkarın. Ek paket, eski `01_eda.ipynb` veya `configs/experiment.json` dosyasını değiştirmez.
3. Proje kökünde ortamı etkinleştirin (`source .venv/bin/activate`) ve gerekirse `python -m pip install -r requirements.txt` çalıştırın (Aşama 1'deki requirements zaten torch içerir).
4. `python -m pytest -q` çalıştırın. **20 testin tamamının** geçmesi beklenir (ortam farklılıkları varsa geri bildirin).
5. `jupyter lab` açın; `02_training_pilot.ipynb` içindeki tüm hücreleri **Restart & Run All** ile çalıştırın.
6. `results/diagnostics/stage2_m1_training_history.csv` ve `figures/diagnostics/stage2_m1_training_diagnostic.png` oluştuğunu doğrulayın.
7. `best_monitor_bce` ve `restored_monitor_bce` değerlerinin (yuvarlama hassasiyetinde) eşit olmasını kontrol edin. `fit_rows=1866`, `monitor_rows=330` ve `input_dim=62` beklenir.
8. Notebook'u kaydedin; `pytest` çıktısını ve notebook'u benimle paylaşabilirsiniz.

## Kritik notlar

- Bu notebook **12 epoch'luk tanısal pilot** çalıştırır; hocanın istediği 150-epoch üst sınırına göre **zorunlu nested CV deneyleri değildir**.
- Bağımsız test verileri ve outer-evaluation sonuçları pilotta değerlendirilmez.
- Projenizde `data/bank-additional.csv` olmalıdır; bulunmazsa `src/data.py` resmî UCI kaynağından yalnızca küçük sürümü indirir.
- Projedeki `results/dataset_split.csv` ve `results/split_manifest.json` dosyalarını silmeyin veya değiştirmeyin. Bölünme SHA256 kontrolüyle sabitlenmiştir.
- Bu pakette **ham CSV, `.venv/`, cache veya gereksiz medya dosyaları yoktur**.
- Gerçek nested CV deneylerine başlamadan önce M1–M6 adayları ve hipotezler Git'e commit edilmelidir.
