"""Metot duzeyi risk modelini egitir ve backend'in kullanmasi icin kaydeder.

Calistirma (proje klasorunden):
    python src/ml/model_kaydet.py

Cikti: models/metot_risk_model.joblib (git'e konmaz, her makinede bu script ile uretilir)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

kok = Path(__file__).resolve().parents[2]
train_yolu = kok / "data" / "processed" / "train_metotlar_ornek.parquet"
val_yolu = kok / "data" / "processed" / "val_metotlar.parquet"
model_yolu = kok / "models" / "metot_risk_model.joblib"

hedef = "hatali"
bilgi_kolonlari = ["metot", "repo", "filepath", "commit"]  # model icin degil, sadece takip icin

# Dosya duzeyi ozellikler canli kullanimda yaniltici: kucuk/az metotlu dosyalardaki her metoda
# (2 satirlik bir fonksiyona bile) yuksek risk veriyordu. Val skorunu da train'de gorulen dosyalari
# taniyarak sisiriyorlar (32 ozellik 0.77 -> dosya haric 0.64). Bu yuzden modele alinmiyor.
dosya_ozellikleri = ["dosya_nloc", "dosya_metot_sayisi"]


def Model_Egit(x_train, y_train):
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(x_train, y_train)
    return model


train = pd.read_parquet(train_yolu)
val = pd.read_parquet(val_yolu)
ozellikler = [kolon for kolon in train.columns if kolon not in bilgi_kolonlari + [hedef] + dosya_ozellikleri]

model = Model_Egit(train[ozellikler], train[hedef])
val_olasilik = model.predict_proba(val[ozellikler])[:, 1]
roc = roc_auc_score(val[hedef], val_olasilik)
pr = average_precision_score(val[hedef], val_olasilik)

# Olasiliklar cok kucuk (hatali orani ~%1-4) oldugu icin kullaniciya ham olasilik yerine
# 0-100 arasi yuzdelik skor gosterilir: "bu metot val'deki metotlarin yuzde kacindan daha riskli?"
yuzdelikler = np.quantile(val_olasilik, np.linspace(0, 1, 101))

model_yolu.parent.mkdir(exist_ok=True)
joblib.dump(
    {
        "model": model,
        "ozellikler": ozellikler,
        "yuzdelikler": yuzdelikler,
        "val_roc_auc": round(roc, 4),
        "val_pr_auc": round(pr, 4),
        "egitim_metot_sayisi": len(train),
    },
    model_yolu,
)

print("Ozellik sayisi:", len(ozellikler))
print("Train metot sayisi:", len(train))
print(f"Val ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f} | rastgele PR-AUC: {val[hedef].mean():.4f}")
print("Kaydedildi:", model_yolu)
