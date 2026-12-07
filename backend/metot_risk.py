"""Yuklenen Python kodundaki metotlar icin ML risk skoru (CRA-30 / T20).

Defectors ile egitilen metot duzeyi modeli kullanir. Ozellikler egitimdeki ile ayni
fonksiyonla (src/ml/label_methods.py -> Metotlari_Cikar) uretilir; boylece egitim ve
canli tahmin arasinda ozellik farki olmaz.

Model dosyasi yoksa (models/metot_risk_model.joblib) ML skoru uretilmez, analiz yine calisir.
Modeli uretmek icin: python src/ml/model_kaydet.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

kok = Path(__file__).resolve().parent.parent
if str(kok) not in sys.path:
    sys.path.insert(0, str(kok))

from src.ml.label_methods import Metotlari_Cikar  # noqa: E402

model_yolu = kok / "models" / "metot_risk_model.joblib"
desteklenen_uzantilar = {".py"}  # model sadece Python koduyla egitildi

_onbellek = {}


def Modeli_Yukle():
    """Model paketini bir kez yukler; dosya yoksa None doner."""
    if "paket" not in _onbellek:
        _onbellek["paket"] = joblib.load(model_yolu) if model_yolu.exists() else None
    return _onbellek["paket"]


def Model_Bilgisi():
    paket = Modeli_Yukle()
    if paket is None:
        return {"available": False, "reason": "models/metot_risk_model.joblib bulunamadi"}
    return {
        "available": True,
        "name": "HistGradientBoosting (Defectors, metot duzeyi)",
        "languages": sorted(uzanti.lstrip(".") for uzanti in desteklenen_uzantilar),
        "feature_count": len(paket["ozellikler"]),
        "val_roc_auc": paket["val_roc_auc"],
        "val_pr_auc": paket["val_pr_auc"],
    }


def Risk_Seviyesi(skor):
    if skor >= 95:
        return "Çok yüksek"
    if skor >= 80:
        return "Yüksek"
    if skor >= 50:
        return "Orta"
    return "Düşük"


def Metot_Risklerini_Hesapla(dosya_adi, kaynak_kod):
    """Dosyadaki her metot icin ML riskini lizard'in metot sirasiyla dondurur.

    Donus: [{"method", "ml_probability", "ml_risk_score", "ml_risk_level"}, ...]
    Model yoksa veya dil desteklenmiyorsa None doner.
    """
    paket = Modeli_Yukle()
    if paket is None or Path(dosya_adi).suffix.lower() not in desteklenen_uzantilar:
        return None

    metotlar = Metotlari_Cikar(dosya_adi, kaynak_kod, set())
    if not metotlar:
        return []

    tablo = pd.DataFrame(metotlar)
    # Ayristirilamayan metotlarda ast/halstead ozellikleri None gelir; model bunlari bos deger (NaN) olarak isler
    x = tablo[paket["ozellikler"]].astype(float)
    olasiliklar = paket["model"].predict_proba(x)[:, 1]

    # Val'deki olasilik dagilimina gore yuzdelik skor (0-100)
    skorlar = np.clip(np.searchsorted(paket["yuzdelikler"], olasiliklar, side="right") - 1, 0, 100)

    sonuc = []
    for ad, olasilik, skor in zip(tablo["metot"], olasiliklar, skorlar):
        sonuc.append({
            "method": ad,
            "ml_probability": round(float(olasilik), 4),
            "ml_risk_score": int(skor),
            "ml_risk_level": Risk_Seviyesi(skor),
        })
    return sonuc
