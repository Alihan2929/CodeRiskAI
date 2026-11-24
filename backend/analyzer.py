"""
Proje analizi: statik analiz + ML risk skoru.

Adimlar:
1) Klasordeki desteklenen kod dosyalarini bul.
2) Python dosyalarinda metotlari ve metriklerini py_features.py ile cikar
   (Defectors modelinin egitildigi kodun aynisi). Python 3 olarak
   ayristirilamayan dosyalarda lizard ile yalnizca satir ve karmasiklik alinir.
3) Python metotlarinin metriklerini modele ver ve kusur olasiligi al.
4) Dosya bazinda ve proje bazinda ozet cikar.
"""

from pathlib import Path

import lizard

try:
    from .py_features import extract_methods
    from . import model_service
except ImportError:
    from py_features import extract_methods
    import model_service

# Bu klasorler taranmaz (derleme ciktisi, bagimliliklar vb.)
SKIP_DIRS = {
    ".git", "build", "dist", "out", "target", ".venv", "venv",
    "node_modules", "__pycache__", "site-packages",
}

# Yalnizca Python kodu analiz edilir (model Defectors Python projeleriyle egitildi)
SUPPORTED_EXTENSIONS = {".py"}

# Uyari esikleri
COMPLEXITY_LIMIT = 10     # cyclomatic complexity
METHOD_LINES_LIMIT = 50   # metot satir sayisi
FILE_LINES_LIMIT = 300    # dosya satir sayisi


def find_source_files(project_path):
    files = []
    for path in project_path.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def _python_functions(source, path):
    """Python dosyasi: metotlar ve model metrikleri (py_features)."""
    functions, metrics = [], []
    for m in extract_methods(source, str(path)):
        f = m["features"]
        functions.append({"name": m["qualname"], "start_line": m["start_line"],
                          "end_line": m["end_line"], "nloc": f["nloc"],
                          "cyclomatic_complexity": f["cyclomatic_complexity"]})
        metrics.append(f)
    return functions, metrics


def _lizard_functions(source, path):
    """Ayristirilamayan Python dosyasi: lizard ile satir/karmasiklik; ML metrigi yok."""
    functions = []
    for f in lizard.analyze_file.analyze_source_code(str(path), source).function_list:
        functions.append({"name": f.name, "start_line": f.start_line, "end_line": f.end_line,
                          "nloc": f.nloc, "cyclomatic_complexity": f.cyclomatic_complexity})
    return functions, [None] * len(functions)


def analyze_file(path, relative_name):
    """Tek bir dosyayi analiz eder.

    Dondurur: (dosya_bilgisi, metot_listesi, metrik_listesi)
    metrik_listesi metot_listesi ile ayni siradadir; ayristirilamayan
    dosyalarda elemanlar None'dir (ML skoru yok).
    """
    language = path.suffix.lower().lstrip(".")
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()

    parse_note = None
    try:
        functions, metrics = _python_functions(source, path)
    except (SyntaxError, ValueError, RecursionError):
        # Ornegin Python 2 kodu: statik metrikler yine de lizard ile cikarilir
        functions, metrics = _lizard_functions(source, path)
        parse_note = "Python 3 olarak ayrıştırılamadı (ML skoru yok)"

    non_empty_lines = sum(1 for line in lines if line.strip())
    max_complexity = max((f["cyclomatic_complexity"] for f in functions), default=0)
    long_method_count = sum(1 for f in functions if f["nloc"] >= METHOD_LINES_LIMIT)

    warnings = []
    if non_empty_lines >= FILE_LINES_LIMIT:
        warnings.append("Uzun dosya")
    if max_complexity >= COMPLEXITY_LIMIT:
        warnings.append("Karmaşık metot")
    if long_method_count > 0:
        warnings.append("Uzun metot")
    if parse_note:
        warnings.append(parse_note)

    file_info = {
        "file": relative_name,
        "language": language,
        "non_empty_lines": non_empty_lines,
        "method_count": len(functions),
        "max_method_complexity": max_complexity,
        "long_method_count": long_method_count,
        "long_file_warning": non_empty_lines >= FILE_LINES_LIMIT,
        "complex_method_warning": max_complexity >= COMPLEXITY_LIMIT,
        "warnings": warnings,
    }

    methods = []
    for f in functions:
        methods.append({
            "file": relative_name,
            "language": language,
            "method": f["name"],
            "start_line": f["start_line"],
            "end_line": f["end_line"],
            "lines": f["nloc"],
            "cyclomatic_complexity": f["cyclomatic_complexity"],
            "complexity_warning": f["cyclomatic_complexity"] >= COMPLEXITY_LIMIT,
            "long_method_warning": f["nloc"] >= METHOD_LINES_LIMIT,
        })
    return file_info, methods, metrics


def add_ml_scores(methods, metrics):
    """Python metotlarina modelin tahminini ekler.

    Model dosyasi yoksa veya hata olursa statik analiz yine de doner;
    hata mesaji arayuzde gosterilir.
    """
    ml_info = {"available": False, "threshold": None, "risk_cutoffs": None,
               "error": None, "scored_methods": 0, "unscored_methods": 0}
    scorable = [(m, x) for m, x in zip(methods, metrics) if x is not None]
    ml_info["unscored_methods"] = len(methods) - len(scorable)
    if not scorable:
        ml_info["available"] = True
        return ml_info

    try:
        predictions, threshold, cutoffs = model_service.predict_many([x for _, x in scorable])
    except Exception as error:
        ml_info["error"] = str(error)
        return ml_info

    for (method, _), prediction in zip(scorable, predictions):
        method.update(prediction)   # defect_probability, risk_level, ml_prediction
    ml_info.update(available=True, threshold=threshold, risk_cutoffs=cutoffs,
                   scored_methods=len(scorable))
    return ml_info


def analyze_project(project_path):
    project_path = Path(project_path)
    if not project_path.is_dir():
        raise FileNotFoundError(f"Proje klasoru bulunamadi: {project_path}")

    files = []
    methods = []
    metrics = []

    for path in find_source_files(project_path):
        relative_name = path.relative_to(project_path).as_posix()
        try:
            file_info, file_methods, file_metrics = analyze_file(path, relative_name)
        except Exception as error:
            # Bozuk bir dosya tum analizi durdurmasin
            files.append({
                "file": relative_name, "language": path.suffix.lower().lstrip("."),
                "error": str(error), "non_empty_lines": 0, "method_count": 0,
                "max_method_complexity": 0, "long_method_count": 0,
                "long_file_warning": False, "complex_method_warning": False,
                "warnings": ["Dosya okunamadı"],
            })
            continue
        files.append(file_info)
        methods.extend(file_methods)
        metrics.extend(file_metrics)

    ml_info = add_ml_scores(methods, metrics)

    # Dosya bazinda: en riskli metodun olasiligi ve riskli metot sayisi
    for file_info in files:
        file_methods = [m for m in methods
                        if m["file"] == file_info["file"] and "defect_probability" in m]
        if file_methods:
            riskiest = max(file_methods, key=lambda m: m["defect_probability"])
            file_info["max_defect_probability"] = riskiest["defect_probability"]
            file_info["max_risk_level"] = riskiest["risk_level"]
            file_info["risky_method_count"] = sum(m["ml_prediction"] == "Kusurlu" for m in file_methods)

    # Proje ozeti
    languages = {}
    for file_info in files:
        language = file_info["language"]
        languages[language] = languages.get(language, 0) + 1

    summary = {
        "file_count": len(files),
        "method_count": len(methods),
        "long_file_count": sum(f["long_file_warning"] for f in files),
        "complex_file_count": sum(f["complex_method_warning"] for f in files),
        "complex_method_count": sum(m["complexity_warning"] for m in methods),
        "long_method_count": sum(m["long_method_warning"] for m in methods),
        "languages": languages,
    }

    scored = [m for m in methods if "defect_probability" in m]
    if scored:
        summary["risky_method_count"] = sum(m["ml_prediction"] == "Kusurlu" for m in scored)
        summary["avg_defect_probability"] = round(
            sum(m["defect_probability"] for m in scored) / len(scored), 2)

    return {"files": files, "methods": methods, "summary": summary, "ml": ml_info}
