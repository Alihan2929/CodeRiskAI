# CodeRiskAI

Python kodundaki hata riskini metot düzeyinde tahmin eden proje: Defectors veri setiyle (açık kaynak Python projeleri) eğitilmiş Random Forest modeli + kod karmaşıklığı analizi + web arayüzü.

## Kurulum ve çalıştırma (Windows / VS Code)

Proje klasöründe (içinde `backend`, `frontend`, `src` klasörleri olan yer) terminal aç:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

Sonra tarayıcıda şu adresi aç: http://127.0.0.1:8000

Sunucuyu durdurmak için terminalde `Ctrl + C`.

Arayüz istekleri kendisini yayınlayan sunucuya gönderir; yani yerelde çalıştırınca yerel backend kullanılır. Arayüzü backend'den ayrı bir adreste yayınlarsan, `index.html` içindeki betikten önce `window.CODERISK_API = "https://backend-adresin"` tanımla.

## Modeli yeniden üretme (Defectors)

Ham veri: `data/raw/line_bug_prediction_splits/` (Defectors, line_bug_prediction). Her satır bir Python dosyası; `lines` sütunu o dosyadaki hatalı satırlar.

```powershell
python src/defectors/build_dataset.py   # ham veri -> data/processed/defectors/time/{train,val,test}.parquet
python src/defectors/train.py           # model -> models/defectors_model.joblib, raporlar -> reports/defectors/
```

- **Etiket:** Dosyadaki her metot için, metodun kendi satırlarından (iç fonksiyonlar hariç) en az biri hatalı satırsa metot "kusurlu" sayılır.
- **Metrikler:** `backend/py_features.py` ile hesaplanır (ast + lizard + radon). Sunucu da yüklenen koddan aynı modülle hesaplar; eğitim ve tahmin arasında metrik farkı yoktur.
- **Bölme:** Defectors'un zamana göre (time) bölmesi kullanılır: model geçmiş commit'lerle eğitilip daha yeni commit'lerde test edilir.
- **Tekrarlar:** Aynı metot aynı haliyle birçok commit'te geçtiği için her kümede tek kayıt tutulur; val/test'te, train'de birebir aynısı olan metotlar çıkarılır.
- **Model:** Random Forest (150 ağaç, yaprak başına en az 100 örnek). Olasılıklar ve karar eşiği yalnızca doğrulama verisiyle ayarlanır; test verisi nihai sonuç için bir kez kullanılır.

## Arayüz sayfaları
- **Genel Bakış:** Modelin test sonuçları (PR-AUC, precision, recall, ROC-AUC), model bilgisi (model ailesi, özellik sayısı, karar eşiği), özellik önemleri ve doğrulama verisindeki eşik karşılaştırması. Veriler `reports/defectors/` klasöründen okunur.
- **Kod Analizi:** Python (`.py`) dosyaları veya `.zip` proje arşivi yükle (ZIP içinden yalnızca `.py` dosyaları alınır). Dosya/metot sayısı, satır sayısı, cyclomatic complexity, uzun ve karmaşık metot uyarıları ve **her metot için ML kusur riski** hesaplanır: metodun metrikleri Defectors modeline verilir.
- **Raporlar:** Son 20 analizin özeti tarayıcıda (localStorage) saklanır; sunucuya kaydedilmez.

## Model hangi metrikleri kullanıyor
`backend/py_features.py` her Python fonksiyonu/metodu için 27 metrik çıkarır:

| Grup | Metrikler | Kaynak |
|---|---|---|
| Boyut | `nloc`, `loc`, `token_count`, `comment_lines`, `has_docstring` | lizard, ast, tokenize |
| Karmaşıklık | `cyclomatic_complexity`, `max_nesting`, `if_count`, `loop_count`, `try_count`, `bool_op_count` | lizard, ast |
| Yapı | `parameter_count`, `return_count`, `call_count`, `raise_count`, `comprehension_count`, `nested_def_count`, `local_var_count`, `attribute_count`, `decorator_count`, `is_method`, `is_async` | ast |
| Halstead | `halstead_volume`, `halstead_difficulty`, `halstead_effort` | radon |
| Dosya bağlamı | `file_nloc`, `file_method_count` | lizard, ast |

**Risk seviyesi:** Kusurlu metot oranı düşük (%5–6) olduğu için olasılıklar küçüktür. Olasılıklar doğrulama verisiyle kalibre edilir (Platt). Karar eşiği doğrulamada F1'i en yüksek eşiktir; eşiği geçen metot "Kusurlu" ve en az **Yüksek** risklidir. Doğrulama verisindeki ortancanın altı **Düşük**, ortanca ile eşik arası **Orta**, en riskli %5 **Çok yüksek**.

## API uçları
| Uç | Ne yapar |
|---|---|
| `GET /api/health` | Sunucu çalışıyor mu |
| `GET /api/model-info` | Model bilgisi ve rapor sonuçları |
| `GET /api/sample` | Defectors test verisinden rastgele metot ve gerçek etiketi (arayüzde kullanılmıyor, `/docs` sayfasından denenebilir) |
| `POST /api/predict` | 27 metriği JSON olarak al, risk tahmini döndür (arayüzde kullanılmıyor, `/docs` sayfasından denenebilir) |
| `POST /api/analyze` | Kod dosyaları / ZIP al, statik analiz döndür |

Otomatik test sayfası: http://127.0.0.1:8000/docs

## Sınırlar (dürüst not)
- Yalnızca Python 3 kodu puanlanır. Python 2 sözdizimi gibi ayrıştırılamayan dosyalarda yalnızca satır ve karmaşıklık gösterilir.
- Etiketler Defectors'taki hata düzelten commit'lerden türetilmiştir; hiç düzeltilmemiş hatalar "kusursuz" görünür. Skoru kesin bir hata olasılığı değil, **proje içindeki göreli risk sıralaması** olarak yorumla.
- Model statik metriklere dayanır (geçmiş değişiklik bilgisi kullanılmaz); satır sayısı ve karmaşıklık güçlü sinyallerdir, bu yüzden uzun ama basit metotlar da yüksek skor alabilir.
- Yükleme limitleri: tek dosya 25 MB, toplam yükleme 60 MB, ZIP'lerden açılan toplam içerik 200 MB. ZIP içinde klasör dışına çıkan (`..`, `C:\...` gibi) yollar atlanır.
- `models/*.joblib` dosyaları `requirements.txt` içindeki scikit-learn sürümüyle eğitildi; sürümü değiştirirsen `src/defectors/train.py` ile modeli yeniden eğit.
