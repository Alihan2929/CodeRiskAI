"""T27 - Temel modeller (LR, RF) ve ilk projeler arasi sonuclar.

Iki deneme yapar, ikisinde de canli modeldeki 30 ozellik kullanilir (dosya ozellikleri haric):
  1) Zaman bolmesi: train orneklemiyle egit, val ile degerlendir (canli modelin senaryosu).
  2) Projeler arasi (leave-one-project-out): train orneklemindeki her repo icin, model o repo
     haric diger repolarla egitilir ve hic gormedigi o repoda test edilir.

Modeller: Lojistik Regresyon, Random Forest, HistGradientBoosting (canli model, karsilastirma icin).
Test seti kullanilmaz; final degerlendirme icin saklaniyor.

Calistirma (proje klasorunden):
    python src/ml/temel_modeller.py

Ciktilar: reports/temel_modeller_val.csv, reports/temel_modeller_projeler_arasi.csv
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

kok = Path(__file__).resolve().parents[2]
train_yolu = kok / "data" / "processed" / "train_metotlar_ornek.parquet"
val_yolu = kok / "data" / "processed" / "val_metotlar.parquet"
rapor_klasoru = kok / "reports"

hedef = "hatali"
bilgi_kolonlari = ["metot", "repo", "filepath", "commit"]
dosya_ozellikleri = ["dosya_nloc", "dosya_metot_sayisi"]  # model_kaydet.py ile ayni gerekce

# Projeler arasi sonuc, cok az hatali metodu olan repoda guvenilir olmaz
min_hatali_metot = 30


def Modelleri_Olustur():
    """Her cagrida egitilmemis yeni modeller dondurur."""
    return {
        # Metrikler cok carpik (orn. halstead_effort), log1p ile sikistirilip olceklenir.
        # ast/radon ozellikleri parse edilemeyen metotlarda bos; medyan ile doldurulur.
        "Lojistik Regresyon": make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log1p),
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=20,
                max_samples=0.3,  # her agac verinin %30'u ile egitilir, sure icin
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    }


def Skorla(y_gercek, olasiliklar):
    return roc_auc_score(y_gercek, olasiliklar), average_precision_score(y_gercek, olasiliklar)


def Zaman_Bolmesi_Denemesi(train, val, ozellikler):
    satirlar = []
    for ad, model in Modelleri_Olustur().items():
        baslangic = time.time()
        model.fit(train[ozellikler], train[hedef])
        olasilik = model.predict_proba(val[ozellikler])[:, 1]
        roc, pr = Skorla(val[hedef], olasilik)
        satirlar.append({"model": ad, "roc_auc": roc, "pr_auc": pr, "sure_sn": time.time() - baslangic})
        print(f"  {ad:22} ROC-AUC {roc:.4f} | PR-AUC {pr:.4f} | {time.time() - baslangic:.0f} sn")
    return pd.DataFrame(satirlar)


def Projeler_Arasi_Denemesi(train, ozellikler):
    hatali_sayilari = train.groupby("repo")[hedef].sum()
    test_repolari = hatali_sayilari[hatali_sayilari >= min_hatali_metot].index.sort_values()
    print(f"  {len(test_repolari)} repo test ediliyor (en az {min_hatali_metot} hatali metodu olanlar)")

    satirlar = []
    for repo in test_repolari:
        egitim = train[train["repo"] != repo]
        test = train[train["repo"] == repo]
        for ad, model in Modelleri_Olustur().items():
            model.fit(egitim[ozellikler], egitim[hedef])
            roc, pr = Skorla(test[hedef], model.predict_proba(test[ozellikler])[:, 1])
            satirlar.append({
                "repo": repo,
                "model": ad,
                "metot_sayisi": len(test),
                "hatali_orani": test[hedef].mean(),
                "roc_auc": roc,
                "pr_auc": pr,
            })
        print(f"  {repo:15} bitti")
    return pd.DataFrame(satirlar)


if __name__ == "__main__":
    train = pd.read_parquet(train_yolu)
    val = pd.read_parquet(val_yolu)
    ozellikler = [k for k in train.columns if k not in bilgi_kolonlari + [hedef] + dosya_ozellikleri]
    print(f"Train: {len(train)} metot | Val: {len(val)} metot | Ozellik: {len(ozellikler)}")

    print(f"\n=== 1) Zaman bolmesi (train -> val) | rastgele PR-AUC: {val[hedef].mean():.4f} ===")
    val_sonuclari = Zaman_Bolmesi_Denemesi(train, val, ozellikler)

    print("\n=== 2) Projeler arasi (leave-one-project-out, train orneklemi) ===")
    projeler_arasi = Projeler_Arasi_Denemesi(train, ozellikler)

    # PR-AUC repodan repoya hatali oranina gore degisir; karsilastirma icin rastgeleye oranini da veriyoruz
    projeler_arasi["pr_auc_kazanci"] = projeler_arasi["pr_auc"] / projeler_arasi["hatali_orani"]
    ozet = projeler_arasi.groupby("model")[["roc_auc", "pr_auc", "pr_auc_kazanci"]].agg(["median", "min", "max"])
    print("\nRepo bazinda ozet (medyan / min / max):")
    print(ozet.round(3).to_string())

    tablo = projeler_arasi.pivot(index="repo", columns="model", values="roc_auc").round(3)
    print("\nRepo bazinda ROC-AUC:")
    print(tablo.to_string())

    rapor_klasoru.mkdir(exist_ok=True)
    val_sonuclari.round(4).to_csv(rapor_klasoru / "temel_modeller_val.csv", index=False)
    projeler_arasi.round(4).to_csv(rapor_klasoru / "temel_modeller_projeler_arasi.csv", index=False)
    print("\nSonuclar reports/ klasorune yazildi.")
