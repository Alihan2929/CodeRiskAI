"""Arayuzdeki 'Genel Bakis' sayfasi icin Defectors modelinin rapor dosyalarini uretir.

Kayitli modeli (models/metot_risk_model.joblib) val seti uzerinde degerlendirir:
  - reports/defectors_ozellik_onemi.csv     : permutation importance (ROC-AUC dususu, paya cevrilmis)
  - reports/defectors_esik_karsilastirmasi.csv : risk skoru esigine gore precision / recall / F1

Calistirma (proje klasorunden, once model_kaydet.py calismis olmali):
    python src/ml/defectors_raporlari.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

kok = Path(__file__).resolve().parents[2]
val_yolu = kok / "data" / "processed" / "val_metotlar.parquet"
model_yolu = kok / "models" / "metot_risk_model.joblib"
rapor_klasoru = kok / "reports"

hedef = "hatali"
risk_esikleri = [50, 60, 70, 80, 90, 95, 99]  # risk skoru (0-100) esikleri


def Risk_Skorlari(paket, olasiliklar):
    """Olasiligi val dagilimindaki yuzdelige cevirir (backend/metot_risk.py ile ayni)."""
    return np.clip(np.searchsorted(paket["yuzdelikler"], olasiliklar, side="right") - 1, 0, 100)


def Esik_Tablosu(y_gercek, skorlar):
    satirlar = []
    toplam_hatali = y_gercek.sum()
    for esik in risk_esikleri:
        isaretli = skorlar >= esik
        dogru = (isaretli & (y_gercek == 1)).sum()
        precision = dogru / isaretli.sum() if isaretli.sum() else 0.0
        recall = dogru / toplam_hatali if toplam_hatali else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        satirlar.append({
            "threshold": esik / 100,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "isaretlenen_oran": isaretli.mean(),
        })
    return pd.DataFrame(satirlar)


if __name__ == "__main__":
    paket = joblib.load(model_yolu)
    ozellikler = paket["ozellikler"]
    val = pd.read_parquet(val_yolu)
    x_val = val[ozellikler].astype(float)
    y_val = val[hedef].to_numpy()

    skorlar = Risk_Skorlari(paket, paket["model"].predict_proba(x_val)[:, 1])
    esikler = Esik_Tablosu(y_val, skorlar)
    print(esikler.round(4).to_string(index=False))

    # Permutation importance: ozellik karistirilinca ROC-AUC ne kadar dusuyor?
    ornek = val.sample(n=60000, random_state=42)
    onem = permutation_importance(
        paket["model"],
        ornek[ozellikler].astype(float),
        ornek[hedef],
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
    )
    dusus = pd.Series(np.clip(onem.importances_mean, 0, None), index=ozellikler)
    onem_tablosu = (dusus / dusus.sum()).sort_values(ascending=False).rename("importance")
    print(onem_tablosu.head(10).round(4).to_string())

    rapor_klasoru.mkdir(exist_ok=True)
    esikler.round(4).to_csv(rapor_klasoru / "defectors_esik_karsilastirmasi.csv", index=False)
    onem_tablosu.round(4).rename_axis("feature").reset_index().to_csv(
        rapor_klasoru / "defectors_ozellik_onemi.csv", index=False
    )
    print("Raporlar reports/ klasorune yazildi.")
