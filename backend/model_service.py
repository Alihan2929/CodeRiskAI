"""
Model islemleri: modeli yukleme, tahmin yapma, rapor dosyalarini okuma.

Random Forest modeli, Defectors veri setinden (acik kaynak Python projeleri)
uretilen metot duzeyi verisiyle src/defectors/train.py ile egitilip models/
klasorune kaydedildi.
Sunucu modeli yeniden egitmez; sadece yukler ve tahmin yapar.
"""

import csv
import math
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "defectors_model.joblib"
REPORTS_DIR = ROOT / "reports" / "defectors"
SAMPLE_PATH = ROOT / "data" / "processed" / "defectors" / "time" / "test.parquet"

# Model ilk istekte yuklenir, sonra bellekte tutulur
loaded_model = None
loaded_metadata = None


def load_model():
    global loaded_model, loaded_metadata
    if loaded_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Model dosyasi bulunamadi. Once src/defectors/build_dataset.py ve "
                "src/defectors/train.py calistir.")
        saved = joblib.load(MODEL_PATH)
        loaded_model, loaded_metadata = saved["model"], saved["metadata"]
    return loaded_model, loaded_metadata


def to_number(value):
    """Degeri sayiya cevirir. Gecersizse (bos, metin, sonsuz) None dondurur."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_report(file_name):
    path = REPORTS_DIR / file_name
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def get_risk_level(probability, cutoffs):
    """Risk seviyesi: dogrulama verisindeki ortancanin alti Dusuk, ortanca ile
    karar esigi arasi Orta, karar esiginin ustu Yuksek, en riskli %5 Cok yuksek.
    Boylece "Kusurlu" denen her metot en az Yuksek gorunur."""
    if probability >= cutoffs["cok_yuksek"]:
        return "Cok yuksek"
    if probability >= cutoffs["yuksek"]:
        return "Yuksek"
    if probability >= cutoffs["orta"]:
        return "Orta"
    return "Dusuk"


def get_model_info():
    """Genel Bakis sayfasinda gosterilen bilgiler."""
    _, metadata = load_model()

    final_results = {}
    rows = read_report("final_test_results.csv")
    if rows:
        final_results = {key: to_number(value) for key, value in rows[0].items()}

    threshold_comparison = [{k: to_number(v) for k, v in row.items()}
                            for row in read_report("validation_threshold_comparison.csv")]

    feature_importance = [{"feature": row["feature"], "importance": to_number(row["importance"])}
                          for row in read_report("feature_importance.csv")]
    feature_importance.sort(key=lambda item: item["importance"] or 0, reverse=True)

    return {
        "model_name": metadata["model_name"],
        "dataset": metadata.get("dataset"),
        "threshold": float(metadata["threshold"]),
        "risk_cutoffs": metadata["risk_cutoffs"],
        "features": list(metadata["feature_names"]),
        "train_methods": metadata.get("train_methods"),
        "train_projects": metadata.get("train_projects"),
        "final_results": final_results,
        "threshold_comparison": threshold_comparison,
        "feature_importance": feature_importance,
    }


def _predict_table(table):
    model, metadata = load_model()
    threshold = float(metadata["threshold"])
    cutoffs = metadata["risk_cutoffs"]
    probabilities = model.predict_proba(table[metadata["feature_names"]].astype(float))[:, 1]
    predictions = []
    for probability in probabilities:
        probability = float(probability)
        predictions.append({
            "defect_probability": round(probability * 100, 2),
            "risk_level": get_risk_level(probability, cutoffs),
            "ml_prediction": "Kusurlu" if probability >= threshold else "Kusursuz",
        })
    return predictions


def predict(metrics):
    """Elle girilen metrikler icin tek tahmin (/api/predict)."""
    _, metadata = load_model()
    clean = {}
    for name in metadata["feature_names"]:
        if name not in metrics:
            raise ValueError(f"Eksik metrik: '{name}'.")
        number = to_number(metrics[name])
        if number is None:
            raise ValueError(f"'{name}' sayisal bir deger olmali.")
        clean[name] = number
    result = _predict_table(pd.DataFrame([clean]))[0]
    result["threshold"] = float(metadata["threshold"])
    return result


def predict_many(metric_rows):
    """Kod Analizi: bircok metot icin tek seferde tahmin.

    Dondurur: (tahmin_listesi, karar_esigi, risk_esikleri)
    """
    _, metadata = load_model()
    threshold = float(metadata["threshold"])
    if not metric_rows:
        return [], threshold, metadata["risk_cutoffs"]
    return _predict_table(pd.DataFrame(metric_rows)), threshold, metadata["risk_cutoffs"]


def get_sample():
    """Test verisinden rastgele bir metot ve gercek etiketi."""
    _, metadata = load_model()
    if not SAMPLE_PATH.exists():
        raise FileNotFoundError("data/processed/defectors/time/test.parquet bulunamadi.")
    row = pd.read_parquet(SAMPLE_PATH).sample(n=1).iloc[0]
    return {
        "repo": row["repo"],
        "file": row["filepath"],
        "method": row["qualname"],
        "metrics": {name: to_number(row[name]) for name in metadata["feature_names"]},
        "actual_defect": bool(row["label"]),
    }
