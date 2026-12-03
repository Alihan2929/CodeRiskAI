import time

import pandas as pd

from label_methods import Metotlari_Cikar


def Split_Isle(split):
    veri_yolu = f"data/raw/line_bug_prediction_splits/time/{split}.parquet.gzip"
    cikti_yolu = f"data/processed/{split}_metotlar.parquet"

    print(f"\n=== {split} ===")
    df = pd.read_parquet(veri_yolu)

    baslangic = time.time()
    tum_metotlar = []
    bos_dosya_sayisi = 0
    hatali_dosya_sayisi = 0

    for sira, satir in enumerate(df.itertuples()):
        if sira % 5000 == 0:
            gecen = round(time.time() - baslangic)
            print(f"{sira} / {len(df)} dosya islendi... ({gecen} sn)")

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
    print("Sure (dakika):", round(sure / 60, 1))
    print("Kaydedildi:", cikti_yolu)


if __name__ == "__main__":
    for split in ["val", "test", "train"]:
        Split_Isle(split)