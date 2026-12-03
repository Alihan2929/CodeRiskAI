import pandas as pd

veri_yolu = "data/raw/line_bug_prediction_splits/time/val.parquet.gzip"

df = pd.read_parquet(veri_yolu)

print("Boyut (satir, kolon):", df.shape)
print("\nKolonlar ve tipleri:")
print(df.dtypes)

print("\nIlk satir (her kolonun ilk 300 karakteri):")
for kolon, deger in df.iloc[0].items():
    print(f"--- {kolon}: {str(deger)[:300]}")

print("Kac dosyada lines bos:", (df["lines"].apply(len) == 0).sum())
print("Kac farkli repo var:", df["repo"].nunique())
print("Tarih araligi:", df["datetime"].min(), "ile", df["datetime"].max())
print("Ilk dosya kac satir:", len(df["content"].iloc[0].decode("utf-8").splitlines()))

print("\n=== Split karsilastirmasi ===")

repolar = {}

for split in ["train", "val", "test"]:
    yol = f"data/raw/line_bug_prediction_splits/time/{split}.parquet.gzip"
    parca = pd.read_parquet(yol, columns=["datetime", "repo", "lines"])

    hatali_mi = parca["lines"].apply(len) > 0
    repolar[split] = set(parca["repo"])

    print(f"\n--- {split} ---")
    print("Dosya sayisi:", len(parca))
    print("Hatali dosya orani:", round(hatali_mi.mean(), 4))
    print("Repo sayisi:", parca["repo"].nunique())
    print("Tarih araligi:", parca["datetime"].min(), "ile", parca["datetime"].max())

ortak = repolar["train"] & repolar["test"]
print("\nTrain ve test'te ortak repo sayisi:", len(ortak))

print("\n=== Val ve test cakisma kontrolu ===")

val_df = pd.read_parquet("data/raw/line_bug_prediction_splits/time/val.parquet.gzip", columns=["commit", "filepath"])
test_df = pd.read_parquet("data/raw/line_bug_prediction_splits/time/test.parquet.gzip", columns=["commit", "filepath"])

val_dosyalar = set(zip(val_df["commit"], val_df["filepath"]))
test_dosyalar = set(zip(test_df["commit"], test_df["filepath"]))

ortak_dosyalar = val_dosyalar & test_dosyalar
print("Val ve test'te ortak dosya sayisi:", len(ortak_dosyalar))