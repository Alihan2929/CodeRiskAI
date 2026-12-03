import pandas as pd
import lizard


def Metotlari_Cikar(dosya_adi, kaynak_kod, hatali_satirlar):
    analiz = lizard.analyze_file.analyze_source_code(dosya_adi, kaynak_kod)
    metotlar = []

    for metot in analiz.function_list:
        hatali_mi = any(metot.start_line <= s <= metot.end_line for s in hatali_satirlar)
        metotlar.append({
            "metot": metot.name,
            "nloc": metot.nloc,
            "cyclomatic_complexity": metot.cyclomatic_complexity,
            "token_count": metot.token_count,
            "parameter_count": metot.parameter_count,
            "length": metot.length,
            "hatali": int(hatali_mi),
        })

    return metotlar

if __name__ == "__main__":
    veri_yolu = "data/raw/line_bug_prediction_splits/time/val.parquet.gzip"

    df = pd.read_parquet(veri_yolu)
    satir = df.iloc[0]

    kaynak_kod = satir["content"].decode("utf-8")
    hatali_satirlar = set(satir["lines"])

    metotlar = Metotlari_Cikar(satir["filepath"], kaynak_kod, hatali_satirlar)
    tablo = pd.DataFrame(metotlar)

    print("Dosya:", satir["filepath"])
    print("Veri setindeki hatali metotlar:", list(satir["methods"]))
    print("Tablo boyutu:", tablo.shape)
    print("Hatali metot sayisi:", tablo["hatali"].sum())
    print()
    print(tablo.to_string())

