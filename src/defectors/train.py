"""
Defectors metot duzeyi verisiyle Random Forest kusur risk modelini egitir.

Girdi : data/processed/defectors/<split>/{train,val,test}.parquet  (build_dataset.py)
Cikti : models/defectors_model.joblib
        reports/defectors/*.csv

Kurallar:
  - Karar esigi ve kalibrasyon yalnizca dogrulama (val) verisiyle yapilir.
  - Test verisi en sonda bir kez, nihai sonuc icin kullanilir.

Kullanim:
  python src/defectors/train.py            # time split (varsayilan)
  python src/defectors/train.py random
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.py_features import FEATURE_NAMES  # noqa: E402

DATA_DIR = ROOT / "data" / "processed" / "defectors"
MODEL_PATH = ROOT / "models" / "defectors_model.joblib"
REPORTS_DIR = ROOT / "reports" / "defectors"
SEED = 42


def load(split, name):
    df = pd.read_parquet(DATA_DIR / split / f"{name}.parquet")
    return df, df[FEATURE_NAMES].astype(float), df["label"].to_numpy()


def best_f1_threshold(y, prob):
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def recall_at_effort(df, y, prob, effort=0.2):
    """Metotlar riske gore siralanip kodun ilk %20'si (NLOC) incelendiginde
    yakalanan kusurlu metot orani (effort-aware degerlendirme)."""
    order = np.argsort(-prob)
    nloc = df["nloc"].to_numpy()[order].astype(float)
    cum = np.cumsum(nloc) / max(nloc.sum(), 1)
    inspected = cum <= effort
    return float(y[order][inspected].sum() / max(y.sum(), 1))


def metrics(df, y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1_score": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "mcc": matthews_corrcoef(y, pred),
        "recall_at_20_effort": recall_at_effort(df, y, prob),
        "base_rate": float(y.mean()),
        "n_methods": int(len(y)),
    }


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "time"
    train_df, X_train, y_train = load(split, "train")
    val_df, X_val, y_val = load(split, "val")
    test_df, X_test, y_test = load(split, "test")
    print(f"train {len(y_train)} (hatali %{100 * y_train.mean():.2f}) | "
          f"val {len(y_val)} (%{100 * y_val.mean():.2f}) | "
          f"test {len(y_test)} (%{100 * y_test.mean():.2f})")

    started = time.time()
    forest = RandomForestClassifier(n_estimators=150, min_samples_leaf=100, n_jobs=-1,
                                    random_state=SEED)
    forest.fit(X_train, y_train)
    print(f"Random Forest egitildi ({time.time() - started:.0f} sn)")

    # Kalibrasyon (Platt): train'de kusurlu orani (%30) val/test'tekinden (%5-6) cok yuksek;
    # ham olasiliklar bu yuzden sisik. Egitilmis orman dondurulup val uzerinde
    # sigmoid kalibrasyonu yapilir. Siralama (ROC-AUC/PR-AUC) degismez.
    model = CalibratedClassifierCV(FrozenEstimator(forest), method="sigmoid")
    model.fit(X_val, y_val)

    val_prob = model.predict_proba(X_val)[:, 1]
    threshold = best_f1_threshold(y_val, val_prob)

    # Risk seviyeleri: val dagiliminin ortanca ve %95 dilimi + karar esigi
    cutoffs = {
        "orta": float(np.quantile(val_prob, 0.50)),
        # "Kusurlu" etiketi ile tutarli olsun: karar esigini gecen metot en az Yuksek
        "yuksek": threshold,
        "cok_yuksek": float(np.quantile(val_prob, 0.95)),
    }

    # Esik karsilastirmasi (val): secilen esigin etrafinda
    grid = sorted(set(np.round(np.quantile(val_prob, [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]), 4))
                  | {round(threshold, 4)})
    thr_rows = []
    for t in grid:
        m = metrics(val_df, y_val, val_prob, float(t))
        thr_rows.append({k: m[k] for k in ("threshold", "accuracy", "precision", "recall", "f1_score")})

    val_results = metrics(val_df, y_val, val_prob, threshold)
    print("Dogrulama:", {k: round(v, 4) if isinstance(v, float) else v for k, v in val_results.items()})

    # Test: yalnizca nihai sonuc
    final = metrics(test_df, y_test, model.predict_proba(X_test)[:, 1], threshold)
    print("Test     :", {k: round(v, 4) if isinstance(v, float) else v for k, v in final.items()})

    # Ozellik onemi: Random Forest'in kendi (ortalama safsizlik azalmasi) onemi
    importance = (pd.DataFrame({"feature": FEATURE_NAMES, "importance": forest.feature_importances_})
                  .sort_values("importance", ascending=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([final]).to_csv(REPORTS_DIR / "final_test_results.csv", index=False)
    pd.DataFrame([val_results]).to_csv(REPORTS_DIR / "validation_results.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(REPORTS_DIR / "validation_threshold_comparison.csv", index=False)
    importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "model": model,
        "metadata": {
            "model_name": "RandomForestClassifier",
            "calibration": "sigmoid (Platt), dogrulama verisiyle",
            "feature_names": list(FEATURE_NAMES),
            "threshold": threshold,
            "risk_cutoffs": cutoffs,
            "dataset": f"Defectors line_bug_prediction ({split} split)",
            "train_methods": int(len(y_train)),
            "train_projects": int(train_df.repo.nunique()),
            "train_base_rate": float(y_train.mean()),
        },
    }, MODEL_PATH, compress=3)
    print(f"Model kaydedildi: {MODEL_PATH}")
    print(f"Raporlar: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
