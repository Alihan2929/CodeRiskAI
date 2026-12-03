import ast
import textwrap
import warnings

import lizard
import pandas as pd
from radon.metrics import h_visit_ast

# Analiz edilen koddaki "invalid escape sequence" gibi uyarilar ekrani doldurmasin
warnings.filterwarnings("ignore", category=SyntaxWarning)

# Sayilacak ast dugum tipleri: ozellik adi -> dugum tipleri
ast_sayilacaklar = {
    "if_sayisi": (ast.If, ast.IfExp),
    "dongu_sayisi": (ast.For, ast.AsyncFor, ast.While),
    "comprehension_sayisi": (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
    "try_sayisi": (ast.Try,),
    "except_sayisi": (ast.ExceptHandler,),
    "raise_sayisi": (ast.Raise,),
    "return_sayisi": (ast.Return,),
    "yield_sayisi": (ast.Yield, ast.YieldFrom),
    "cagri_sayisi": (ast.Call,),
    "lambda_sayisi": (ast.Lambda,),
    "with_sayisi": (ast.With, ast.AsyncWith),
    "assert_sayisi": (ast.Assert,),
    "bool_op_sayisi": (ast.BoolOp,),
    "karsilastirma_sayisi": (ast.Compare,),
    "atama_sayisi": (ast.Assign, ast.AugAssign, ast.AnnAssign),
    "attribute_sayisi": (ast.Attribute,),
    "sabit_sayisi": (ast.Constant,),
}

# Ic ice gecme derinligini artiran yapilar
derinlik_yapilari = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)

ek_ozellik_adlari = list(ast_sayilacaklar) + [
    "max_derinlik",
    "halstead_h1", "halstead_h2", "halstead_n1", "halstead_n2",
    "halstead_volume", "halstead_difficulty", "halstead_effort",
]


def Max_Derinlik(dugum, derinlik=0):
    en_derin = derinlik
    for cocuk in ast.iter_child_nodes(dugum):
        yeni_derinlik = derinlik + 1 if isinstance(cocuk, derinlik_yapilari) else derinlik
        en_derin = max(en_derin, Max_Derinlik(cocuk, yeni_derinlik))
    return en_derin


def Ek_Ozellikler(metot_kodu):
    """Metodun kodundan ast ve radon (Halstead) ozelliklerini cikarir.
    Kod ayristirilamazsa tum degerler None doner (model bunlari bos deger olarak gorur)."""
    try:
        agac = ast.parse(textwrap.dedent(metot_kodu))
    except (SyntaxError, ValueError):
        return {ad: None for ad in ek_ozellik_adlari}

    ozellikler = {ad: 0 for ad in ast_sayilacaklar}
    for dugum in ast.walk(agac):
        for ad, tipler in ast_sayilacaklar.items():
            if isinstance(dugum, tipler):
                ozellikler[ad] += 1

    ozellikler["max_derinlik"] = Max_Derinlik(agac)

    halstead = h_visit_ast(agac).total
    ozellikler["halstead_h1"] = halstead.h1
    ozellikler["halstead_h2"] = halstead.h2
    ozellikler["halstead_n1"] = halstead.N1
    ozellikler["halstead_n2"] = halstead.N2
    ozellikler["halstead_volume"] = halstead.volume
    ozellikler["halstead_difficulty"] = halstead.difficulty
    ozellikler["halstead_effort"] = halstead.effort

    return ozellikler


def Metotlari_Cikar(dosya_adi, kaynak_kod, hatali_satirlar):
    analiz = lizard.analyze_file.analyze_source_code(dosya_adi, kaynak_kod)
    satirlar = kaynak_kod.splitlines()
    metotlar = []

    for metot in analiz.function_list:
        hatali_mi = any(metot.start_line <= s <= metot.end_line for s in hatali_satirlar)
        metot_kodu = "\n".join(satirlar[metot.start_line - 1:metot.end_line])

        bilgiler = {
            "metot": metot.name,
            "nloc": metot.nloc,
            "cyclomatic_complexity": metot.cyclomatic_complexity,
            "token_count": metot.token_count,
            "parameter_count": metot.parameter_count,
            "length": metot.length,
            "dosya_nloc": analiz.nloc,
            "dosya_metot_sayisi": len(analiz.function_list),
        }
        bilgiler.update(Ek_Ozellikler(metot_kodu))
        bilgiler["hatali"] = int(hatali_mi)
        metotlar.append(bilgiler)

    return metotlar


if __name__ == "__main__":
    veri_yolu = "data/raw/line_bug_prediction_splits/time/val.parquet.gzip"

    df = pd.read_parquet(veri_yolu)
    satir = df.iloc[0]

    kaynak_kod = satir["content"].decode("utf-8")
    hatali_satirlar = set(satir["lines"])

    metotlar = Metotlari_Cikar(satir["filepath"], kaynak_kod, hatali_satirlar)
    tablo = pd.DataFrame(metotlar)

    print("Dosya:", satir["filepath"])
    print("Veri setindeki hatali metotlar:", list(satir["methods"]))
    print("Tablo boyutu:", tablo.shape)
    print("Hatali metot sayisi:", tablo["hatali"].sum())
    print("Ayristirilamayan metot sayisi:", tablo["if_sayisi"].isna().sum())
    print()
    # Kolon sayisi fazla oldugu icin hatali iki metodu dikey (transpoze) yazdiriyoruz
    print(tablo[tablo["hatali"] == 1].set_index("metot").T.to_string())
