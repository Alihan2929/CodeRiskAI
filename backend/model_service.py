"""Defectors metot duzeyi modelinin bilgi ve tahmin islemleri (FastAPI'den bagimsiz).

Model: models/metot_risk_model.joblib (src/ml/model_kaydet.py ile uretilir).
Raporlar: reports/ klasorundeki defectors_* ve temel_modeller_* dosyalari
(src/ml/defectors_raporlari.py ve src/ml/temel_modeller.py ile uretilir).
"""

import csv
import math
import statistics
from pathlib import Path

import lizard

try:
    from .metot_risk import Metot_Risklerini_Hesapla, Modeli_Yukle
except ImportError:
    from metot_risk import Metot_Risklerini_Hesapla, Modeli_Yukle

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

MAX_CODE_CHARS = 200_000
RISK_THRESHOLD = 0.80  # risk skoru >= 80 "Yuksek" kabul edilir

# Arayuzdeki "Ornek kod" butonu icin kucuk Python ornekleri
SAMPLE_CODES = [
    '''class UserSyncService:
    def __init__(self, session, model, settings):
        self.session = session
        self.model = model
        self.settings = settings

    def is_audit_enabled(self):
        return bool(self.settings.get("audit"))

    def sync_users(self, client, records, options=None, dry_run=False):
        options = options or {}
        created, updated, skipped, errors = [], [], [], []
        existing = {u.external_id: u for u in self.session.query(self.model).filter(self.model.tenant_id == client.tenant_id)}
        for record in records:
            external_id = record.get("id") or record.get("external_id")
            if not external_id:
                skipped.append(record)
                continue
            try:
                email = (record.get("email") or "").strip().lower()
                if options.get("require_email") and not email:
                    raise ValueError("email missing for %s" % external_id)
                user = existing.get(external_id)
                if user is None:
                    user = self.model(external_id=external_id, tenant_id=client.tenant_id)
                    self.session.add(user)
                    created.append(user)
                elif user.updated_at and record.get("updated_at") and user.updated_at >= record["updated_at"]:
                    skipped.append(record)
                    continue
                else:
                    updated.append(user)
                user.email = email
                user.name = record.get("name") or user.name
                user.is_active = bool(record.get("active", True))
                if record.get("roles"):
                    user.roles = [self.role_cache[r] for r in record["roles"] if r in self.role_cache]
                if self.settings.get("audit") and not dry_run:
                    self.audit.log(client.id, external_id, "sync", {"email": email, "roles": record.get("roles")})
            except (KeyError, ValueError) as exc:
                errors.append((external_id, str(exc)))
                self.logger.warning("sync failed for %s: %s", external_id, exc)
        if dry_run:
            self.session.rollback()
        else:
            self.session.commit()
            self.cache.invalidate("users", client.tenant_id)
        return {"created": len(created), "updated": len(updated), "skipped": len(skipped), "errors": errors}
''',
    '''import json


def load_config(path):
    with open(path) as f:
        return json.load(f)


def merge_settings(defaults, overrides, strict=False):
    result = dict(defaults)
    for key, value in overrides.items():
        if key not in defaults:
            if strict:
                raise KeyError(f"Bilinmeyen ayar: {key}")
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_settings(result[key], value, strict)
        elif value is None:
            result.pop(key, None)
        else:
            result[key] = value
    return result


def is_enabled(settings, name):
    return bool(settings.get(name))
''',
    '''class OrderService:
    def __init__(self, repo, mailer):
        self.repo = repo
        self.mailer = mailer

    def total(self, order):
        return sum(item.price * item.qty for item in order.items)

    def checkout(self, order, coupon=None, notify=True):
        if not order.items:
            raise ValueError("Sepet bos")
        amount = self.total(order)
        if coupon:
            if coupon.expired:
                raise ValueError("Kupon suresi dolmus")
            if coupon.percent:
                amount -= amount * coupon.percent / 100
            elif coupon.amount and coupon.amount < amount:
                amount -= coupon.amount
        try:
            self.repo.save(order, amount)
        except Exception:
            self.repo.rollback()
            raise
        if notify and order.customer.email:
            self.mailer.send(order.customer.email, amount)
        return amount
''',
]


def _read_csv(name):
    path = REPORTS_DIR / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _load():
    paket = Modeli_Yukle()
    if paket is None:
        raise FileNotFoundError("Model dosyasi bulunamadi: models/metot_risk_model.joblib")
    return paket


def get_model_info():
    """Arayuzdeki 'Genel Bakis' ve 'Model' sayfalari icin ozet bilgi."""
    paket = _load()

    thresholds = [{k: _num(v) for k, v in row.items()} for row in _read_csv("defectors_esik_karsilastirmasi.csv")]
    importance = [
        {"feature": row["feature"], "importance": _num(row["importance"])}
        for row in _read_csv("defectors_ozellik_onemi.csv")
    ]
    importance.sort(key=lambda item: item["importance"] or 0, reverse=True)

    comparison = [
        {"model": row["model"], "roc_auc": _num(row["roc_auc"]), "pr_auc": _num(row["pr_auc"])}
        for row in _read_csv("temel_modeller_val.csv")
    ]
    cross = {}
    for row in _read_csv("temel_modeller_projeler_arasi.csv"):
        cross.setdefault(row["model"], []).append(_num(row["roc_auc"]))
    for item in comparison:
        values = [v for v in cross.get(item["model"], []) if v is not None]
        item["cross_project_roc_auc"] = statistics.median(values) if values else None
        item["cross_project_repo_count"] = len(values)

    top10 = next((r for r in thresholds if r.get("threshold") == 0.9), {})
    hgb = next((c for c in comparison if c["model"] == "HistGradientBoosting"), {})

    return {
        "model_name": "HistGradientBoosting",
        "dataset": "Defectors (Python, metot düzeyi)",
        "languages": ["py"],
        "threshold": RISK_THRESHOLD,
        "features": list(paket["ozellikler"]),
        "train_method_count": paket.get("egitim_metot_sayisi"),
        "final_results": {
            "roc_auc": paket["val_roc_auc"],
            "pr_auc": paket["val_pr_auc"],
            "cross_project_roc_auc": hgb.get("cross_project_roc_auc"),
            "recall_top10": top10.get("recall"),
        },
        "threshold_comparison": thresholds,
        "feature_importance": importance,
        "model_comparison": comparison,
    }


def predict_code(code, filename="kod.py"):
    """Python kodundaki her metot icin ML riskini, satir ve karmasiklik bilgisiyle dondurur."""
    _load()
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Analiz icin Python kodu girin.")
    if len(code) > MAX_CODE_CHARS:
        raise ValueError("Kod cok uzun (200.000 karakter siniri).")
    if not filename.lower().endswith(".py"):
        filename += ".py"

    risks = Metot_Risklerini_Hesapla(filename, code) or []
    functions = lizard.analyze_file.analyze_source_code(filename, code).function_list
    if [r["method"] for r in risks] != [f.name for f in functions]:
        raise ValueError("Metotlar eslestirilemedi.")

    methods = []
    for risk, func in zip(risks, functions):
        methods.append({
            **risk,
            "start_line": func.start_line,
            "end_line": func.end_line,
            "nloc": func.nloc,
            "cyclomatic_complexity": func.cyclomatic_complexity,
        })
    methods.sort(key=lambda m: m["ml_probability"], reverse=True)
    return {
        "method_count": len(methods),
        "high_risk_method_count": sum(m["ml_risk_score"] >= RISK_THRESHOLD * 100 for m in methods),
        "threshold": RISK_THRESHOLD,
        "methods": methods,
    }


def get_sample(index=None):
    """'Ornek kod' butonu icin hazir bir Python kodu dondurur."""
    import random

    i = random.randrange(len(SAMPLE_CODES)) if index is None else index % len(SAMPLE_CODES)
    return {"filename": f"ornek_{i + 1}.py", "code": SAMPLE_CODES[i]}
