"""
Python kaynak kodundan metot duzeyinde metrik cikarimi.

Defectors modeli bu modulle egitildi ve sunucu da yuklenen koddan ayni
metrikleri bu modulle hesaplar. Boylece egitim ve tahmin asamasinda
metriklerin tanimi birebir aynidir.

Kaynaklar (T03 denemesindeki karara gore):
  ast    -> metot listesi, satir araligi, parametre sayisi, ic icelik derinligi,
            return / cagri / dongu / try sayilari
  lizard -> NLOC (yorum ve docstring haric kod satiri), token sayisi,
            cyclomatic complexity
  radon  -> Halstead metrikleri (hacim, zorluk, efor)
"""

import ast
import io
import tokenize
import warnings

import lizard
from radon.metrics import h_visit_ast

FEATURE_NAMES = [
    "nloc",                 # yorum/docstring haric kod satiri (lizard)
    "loc",                  # def satirindan son satira kadar toplam satir
    "token_count",          # lizard token sayisi
    "cyclomatic_complexity",
    "parameter_count",      # self/cls haric
    "max_nesting",          # en derin if/for/while/try/with ic iceligi
    "return_count",
    "call_count",
    "loop_count",
    "if_count",
    "try_count",
    "raise_count",
    "bool_op_count",        # and / or
    "comprehension_count",  # liste/sozluk/kume ureteci ve lambda
    "nested_def_count",     # metot icinde tanimlanan fonksiyon/sinif
    "local_var_count",      # atama yapilan farkli yerel ad
    "attribute_count",      # x.y erisimi
    "comment_lines",        # # ile baslayan yorum satiri
    "has_docstring",
    "decorator_count",
    "is_method",            # bir sinifin icinde mi
    "is_async",
    "halstead_volume",
    "halstead_difficulty",
    "halstead_effort",
    "file_nloc",            # metodun bulundugu dosyanin kod satiri
    "file_method_count",    # dosyadaki metot sayisi
]

NESTING_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
if hasattr(ast, "TryStar"):
    NESTING_NODES = NESTING_NODES + (ast.TryStar,)
if hasattr(ast, "Match"):
    NESTING_NODES = NESTING_NODES + (ast.Match,)

FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _walk_own(node):
    """Metodun kendi govdesini dolasir; ic fonksiyon/sinif govdelerine girmez."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        yield child
        if isinstance(child, FUNC_NODES + (ast.ClassDef,)):
            continue
        stack.extend(ast.iter_child_nodes(child))


def _max_nesting(node, depth=0):
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, FUNC_NODES + (ast.ClassDef,)):
            continue
        # elif zinciri ast'de ic ice if olarak gorunur; derinligi artirmamali
        is_elif = (isinstance(node, ast.If) and isinstance(child, ast.If)
                   and len(node.orelse) == 1 and node.orelse[0] is child)
        if isinstance(child, NESTING_NODES) and not is_elif:
            best = max(best, _max_nesting(child, depth + 1))
        else:
            best = max(best, _max_nesting(child, depth))
    return best


def _comment_lines(source):
    """Yorum iceren satir numaralari kumesi."""
    lines = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                lines.add(tok.start[0])
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return lines


def _collect_functions(tree):
    """(node, qualname, is_method) listesi. Sinif ve ic fonksiyonlar dahil."""
    result = []

    def visit(node, prefix, in_class):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, FUNC_NODES):
                name = f"{prefix}{child.name}"
                result.append((child, name, in_class))
                visit(child, name + ".", False)
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.", True)
            else:
                visit(child, prefix, in_class)

    visit(tree, "", False)
    return result


def extract_methods(source, file_name="code.py"):
    """Python kaynak kodundaki her metot icin bilgi ve metrikleri dondurur.

    Dondurur: liste; her eleman
      {"name", "qualname", "start_line", "end_line", "own_lines", "features": {...}}
    own_lines: metodun kendisine ait satirlar (ic fonksiyonlarin satirlari haric);
    egitimde hatali satirlari metoda atamak icin kullanilir.
    Kod ayristirilamazsa (orn. Python 2) SyntaxError firlatir.
    """
    with warnings.catch_warnings():
        # Kullanici kodundaki "\d" gibi kacis dizileri SyntaxWarning uretir; analiz icin onemsiz
        warnings.simplefilter("ignore")
        tree = ast.parse(source)
    functions = _collect_functions(tree)
    if not functions:
        return []

    lizard_info = lizard.analyze_file.analyze_source_code(file_name, source)
    by_line = {}
    for f in lizard_info.function_list:
        by_line.setdefault(f.start_line, f)
    file_nloc = lizard_info.nloc
    comments = _comment_lines(source)

    results = []
    for node, qualname, in_class in functions:
        start, end = node.lineno, node.end_lineno or node.lineno
        liz = by_line.get(start)

        args = node.args
        params = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
        if in_class and params and params[0] in ("self", "cls"):
            params = params[1:]
        param_count = len(params) + (args.vararg is not None) + (args.kwarg is not None)

        counts = dict(return_count=0, call_count=0, loop_count=0, if_count=0, try_count=0,
                      raise_count=0, bool_op_count=0, comprehension_count=0,
                      nested_def_count=0, attribute_count=0)
        local_names = set()
        decision_points = 0
        nested_ranges = []
        for child in _walk_own(node):
            if isinstance(child, ast.Return):
                counts["return_count"] += 1
            elif isinstance(child, ast.Call):
                counts["call_count"] += 1
            elif isinstance(child, (ast.For, ast.AsyncFor, ast.While)):
                counts["loop_count"] += 1
                decision_points += 1
            elif isinstance(child, ast.If):
                counts["if_count"] += 1
                decision_points += 1
            elif isinstance(child, (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())):
                counts["try_count"] += 1
                decision_points += len(child.handlers)
            elif isinstance(child, ast.Raise):
                counts["raise_count"] += 1
            elif isinstance(child, ast.BoolOp):
                counts["bool_op_count"] += len(child.values) - 1
                decision_points += len(child.values) - 1
            elif isinstance(child, (ast.ListComp, ast.DictComp, ast.SetComp,
                                    ast.GeneratorExp, ast.Lambda)):
                counts["comprehension_count"] += 1
            elif isinstance(child, ast.Attribute):
                counts["attribute_count"] += 1
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                local_names.add(child.id)
            if isinstance(child, FUNC_NODES + (ast.ClassDef,)):
                counts["nested_def_count"] += 1
                nested_ranges.append((child.lineno, child.end_lineno or child.lineno))

        try:
            halstead = h_visit_ast(node).total
            h_volume, h_difficulty, h_effort = halstead.volume, halstead.difficulty, halstead.effort
        except Exception:
            h_volume = h_difficulty = h_effort = 0.0

        body = node.body
        has_doc = bool(body and isinstance(body[0], ast.Expr)
                       and isinstance(getattr(body[0], "value", None), ast.Constant)
                       and isinstance(body[0].value.value, str))

        own = set(range(start, end + 1))
        for a, b in nested_ranges:
            own -= set(range(a, b + 1))

        features = {
            "nloc": liz.nloc if liz else len(own),
            "loc": end - start + 1,
            "token_count": liz.token_count if liz else 0,
            "cyclomatic_complexity": liz.cyclomatic_complexity if liz else 1 + decision_points,
            "parameter_count": param_count,
            "max_nesting": _max_nesting(node),
            **counts,
            "local_var_count": len(local_names),
            "comment_lines": sum(1 for line in comments if start <= line <= end),
            "has_docstring": int(has_doc),
            "decorator_count": len(node.decorator_list),
            "is_method": int(in_class),
            "is_async": int(isinstance(node, ast.AsyncFunctionDef)),
            "halstead_volume": float(h_volume),
            "halstead_difficulty": float(h_difficulty),
            "halstead_effort": float(h_effort),
            "file_nloc": file_nloc,
            "file_method_count": len(functions),
        }
        results.append({
            "name": node.name,
            "qualname": qualname,
            "start_line": start,
            "end_line": end,
            "own_lines": own,
            "features": features,
        })
    return results
