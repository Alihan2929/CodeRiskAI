import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

hedef = "hatali"
bilgi_kolonlari = ["metot", "repo", "filepath", "commit"]  # model icin degil, sadece takip icin

lizard_ozellikler = ["nloc", "cyclomatic_complexity", "token_count", "parameter_count", "length"]


def Skorla(y_gercek, skorlar):
    return roc_auc_score(y_gercek, skorlar), average_precision_score(y_gercek, skorlar)


def Model_Egit(x_train, y_train):
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(x_train, y_train)
    return model


train = pd.read_parquet("data/processed/train_metotlar_ornek.parquet")
val = pd.read_parquet("data/processed/val_metotlar.parquet")

tum_ozellikler = [kolon for kolon in train.columns if kolon not in bilgi_kolonlari + [hedef]]

y_train = train[hedef]

print("Train metot sayisi:", len(train), "| hatali orani:", round(y_train.mean(), 4))
print("Val metot sayisi:", len(val), "| hatali orani:", round(val[hedef].mean(), 4))
print("Ozellik sayisi:", len(tum_ozellikler))

# Val'deki hangi dosyalar train'de hic gorulmedi?
# Orneklem degil TAM train'e bakiyoruz: model ileride tam train ile egitilecek,
# "gorulmemis" demek icin en kati olcu bu.
tam_train_dosyalar = pd.read_parquet("data/processed/train_metotlar.parquet", columns=["repo", "filepath"])
gorulen_dosyalar = set(zip(tam_train_dosyalar["repo"], tam_train_dosyalar["filepath"]))
val["gorulmus_dosya"] = [
    (repo, yol) in gorulen_dosyalar for repo, yol in zip(val["repo"], val["filepath"])
]
gorulmemis = ~val["gorulmus_dosya"]

print(
    "Val'de train'de hic gorulmemis dosyalardan gelen metot:",
    gorulmemis.sum(),
    f"({round(gorulmemis.mean() * 100, 1)}%)",
    "| hatali orani:",
    round(val.loc[gorulmemis, hedef].mean(), 4),
)

# Her yontemin val'deki skorlarini (risk puanlarini) topla
skorlar = {}

# 1) Baseline: her ozellik tek basina risk skoru (model yok). Bos degerler 0 kabul edilir.
en_iyi_ozellik, en_iyi_pr = None, 0
for ozellik in tum_ozellikler:
    _, pr = Skorla(val[hedef], val[ozellik].fillna(0))
    if pr > en_iyi_pr:
        en_iyi_ozellik, en_iyi_pr = ozellik, pr
skorlar[f"baseline: {en_iyi_ozellik}"] = val[en_iyi_ozellik].fillna(0)

# 2) Eski model: sadece 5 lizard ozelligi
eski_model = Model_Egit(train[lizard_ozellikler], y_train)
skorlar["model: 5 lizard ozelligi"] = eski_model.predict_proba(val[lizard_ozellikler])[:, 1]

# 3) Yeni model: tum ozellikler
baslangic = time.time()
yeni_model = Model_Egit(train[tum_ozellikler], y_train)
skorlar[f"model: {len(tum_ozellikler)} ozellik"] = yeni_model.predict_proba(val[tum_ozellikler])[:, 1]
print("Yeni model egitim suresi (sn):", round(time.time() - baslangic, 1))

# 4) Dosya ozellikleri haric model: metodun kendisinden ne kadar bilgi geliyor?
dosya_ozellikleri = ["dosya_nloc", "dosya_metot_sayisi"]
metot_ozellikleri = [oz for oz in tum_ozellikler if oz not in dosya_ozellikleri]
metot_model = Model_Egit(train[metot_ozellikleri], y_train)
skorlar[f"model: {len(metot_ozellikleri)} ozellik (dosya haric)"] = metot_model.predict_proba(
    val[metot_ozellikleri]
)[:, 1]

for baslik, maske in [("TUM VAL", slice(None)), ("SADECE TRAIN'DE GORULMEMIS DOSYALAR", gorulmemis)]:
    y = val.loc[maske, hedef]
    print(f"\n=== {baslik} | rastgele PR-AUC: {round(y.mean(), 4)} ===")
    print(f"{'':42} {'ROC-AUC':>8} {'PR-AUC':>8}")
    for ad, skor in skorlar.items():
        roc, pr = Skorla(y, pd.Series(skor, index=val.index)[maske])
        print(f"{ad:42} {roc:8.4f} {pr:8.4f}")

# Hangi ozellikler ise yariyor? Bir ozelligin degerleri karistirilinca
# PR-AUC ne kadar dusuyorsa o ozellik o kadar onemlidir (permutation importance).
print("\n=== Ozellik onemi (32 ozellikli model, val'den 50.000 metot) ===")
val_ornek = val.sample(n=50000, random_state=42)
onem = permutation_importance(
    yeni_model,
    val_ornek[tum_ozellikler],
    val_ornek[hedef],
    scoring="average_precision",
    n_repeats=3,
    random_state=42,
)
onem_tablosu = pd.Series(onem.importances_mean, index=tum_ozellikler).sort_values(ascending=False)
for ozellik, deger in onem_tablosu.head(10).items():
    print(f"{ozellik:25} {deger:8.4f}")
