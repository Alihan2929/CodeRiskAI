import time

import pandas as pd

from label_methods import Metotlari_Cikar

veri_yolu = "data/raw/line_bug_prediction_splits/time/val.parquet.gzip"
cikti_yolu = "data/processed/val_metotlar.parquet"

df = pd.read_parquet(veri_yolu)

baslangic = time.time()
tum_metotlar = []
bos_dosya_sayisi = 0
hatali_dosya_sayisi = 0

for sira, satir in enumerate(df.itertuples()):
    if sira % 1000 == 0:
        print(f"{sira} / {len(df)} dosya islendi...")

    if satir.content is None:
        bos_dosya_sayisi += 1
        continue

    try:
        kaynak_kod = satir.content.decode("utf-8", errors="replace")
        metotlar = Metotlari_Cikar(satir.filepath, kaynak_kod, set(satir.lines))
    except Exception:
        hatali_dosya_sayisi += 1
        continue

    for metot in metotlar:
        metot["repo"] = satir.repo
        metot["filepath"] = satir.filepath
        metot["commit"] = satir.commit
        tum_metotlar.append(metot)

sure = time.time() - baslangic
tablo = pd.DataFrame(tum_metotlar)
tablo.to_parquet(cikti_yolu)

print()
print("Islenen dosya sayisi:", len(df))
print("Icerigi bos dosya sayisi:", bos_dosya_sayisi)
print("Hata veren dosya sayisi:", hatali_dosya_sayisi)
print("Toplam metot sayisi:", len(tablo))
print("Metot duzeyinde hatali orani:", round(tablo["hatali"].mean(), 4))
print("Sure (saniye):", round(sure, 1))
print("Kaydedildi:", cikti_yolu)