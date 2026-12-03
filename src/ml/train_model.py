import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ozellikler = ["nloc", "cyclomatic_complexity", "token_count", "parameter_count", "length"]
hedef = "hatali"

train = pd.read_parquet("data/processed/train_metotlar.parquet", columns=ozellikler + [hedef])
val = pd.read_parquet("data/processed/val_metotlar.parquet", columns=ozellikler + [hedef])

x_train, y_train = train[ozellikler], train[hedef]
x_val, y_val = val[ozellikler], val[hedef]

print("Train metot sayisi:", len(train), "| hatali orani:", round(y_train.mean(), 4))
print("Val metot sayisi:", len(val), "| hatali orani:", round(y_val.mean(), 4))
print("Rastgele tahminin PR-AUC degeri:", round(y_val.mean(), 4))

print("\n=== Baseline: tek ozellik (model yok) ===")
print(f"{'ozellik':25} {'ROC-AUC':>8} {'PR-AUC':>8}")
for ozellik in ozellikler:
    roc = roc_auc_score(y_val, val[ozellik])
    pr = average_precision_score(y_val, val[ozellik])
    print(f"{ozellik:25} {roc:8.4f} {pr:8.4f}")

print("\n=== Model: HistGradientBoosting (5 ozellik) ===")
baslangic = time.time()
model = HistGradientBoostingClassifier(random_state=42)
model.fit(x_train, y_train)
print("Egitim suresi (saniye):", round(time.time() - baslangic, 1))

olasiliklar = model.predict_proba(x_val)[:, 1]
roc = roc_auc_score(y_val, olasiliklar)
pr = average_precision_score(y_val, olasiliklar)
print(f"{'model':25} {roc:8.4f} {pr:8.4f}")
