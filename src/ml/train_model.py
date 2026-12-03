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
y_val = val[hedef]

print("Train metot sayisi:", len(train), "| hatali orani:", round(y_train.mean(), 4))
print("Val metot sayisi:", len(val), "| hatali orani:", round(y_val.mean(), 4))
print("Ozellik sayisi:", len(tum_ozellikler))
print("Rastgele tahminin PR-AUC degeri:", round(y_val.mean(), 4))

sonuclar = []

# 1) Baseline: her ozellik tek basina risk skoru (model yok). Bos degerler 0 kabul edilir.
en_iyi_ozellik, en_iyi_pr = None, 0
for ozellik in tum_ozellikler:
    roc, pr = Skorla(y_val, val[ozellik].fillna(0))
    if pr > en_iyi_pr:
        en_iyi_ozellik, en_iyi_pr = ozellik, pr
        en_iyi_roc = roc
sonuclar.append((f"baseline: {en_iyi_ozellik}", en_iyi_roc, en_iyi_pr))

# 2) Eski model: sadece 5 lizard ozelligi
baslangic = time.time()
eski_model = Model_Egit(train[lizard_ozellikler], y_train)
roc, pr = Skorla(y_val, eski_model.predict_proba(val[lizard_ozellikler])[:, 1])
sonuclar.append(("model: 5 lizard ozelligi", roc, pr))
print("\nEski model egitim suresi (sn):", round(time.time() - baslangic, 1))

# 3) Yeni model: tum ozellikler
baslangic = time.time()
yeni_model = Model_Egit(train[tum_ozellikler], y_train)
yeni_olasiliklar = yeni_model.predict_proba(val[tum_ozellikler])[:, 1]
roc, pr = Skorla(y_val, yeni_olasiliklar)
sonuclar.append((f"model: {len(tum_ozellikler)} ozellik", roc, pr))
print("Yeni model egitim suresi (sn):", round(time.time() - baslangic, 1))

print("\n=== Karsilastirma (val) ===")
print(f"{'':35} {'ROC-AUC':>8} {'PR-AUC':>8}")
for ad, roc, pr in sonuclar:
    print(f"{ad:35} {roc:8.4f} {pr:8.4f}")

# Hangi ozellikler ise yariyor? Bir ozelligin degerleri karistirilinca
# PR-AUC ne kadar dusuyorsa o ozellik o kadar onemlidir (permutation importance).
print("\n=== Ozellik onemi (permutation importance, val'den 50.000 metot) ===")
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
for ozellik, deger in onem_tablosu.head(15).items():
    print(f"{ozellik:25} {deger:8.4f}")
