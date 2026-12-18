# CodeRiskAI

Yazılım kodundaki hata riskini analiz eden proje: **Defectors** veri setindeki gerçek Python projelerinden metot düzeyinde eğitilmiş HistGradientBoosting modeli + kod karmaşıklığı analizi + web arayüzü.

**Canlı:** [coderiskai-frontend.vercel.app](https://coderiskai-frontend.vercel.app) · API: [coderiskai-api.onrender.com](https://coderiskai-api.onrender.com/docs)

> Backend Render'ın ücretsiz planında çalışıyor; uzun süre istek gelmezse uykuya geçer. İlk açılış 30–60 saniye sürebilir, arayüz bu sırada "Sunucu uyku modundan açılıyor" uyarısı gösterir.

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

## Model
- **Veri:** Defectors `line_bug_prediction_splits/time`. Python dosyalarındaki her metot, hatalı bir satır içeriyorsa "hatalı" etiketlenir (`src/ml/label_methods.py`).
- **Özellikler (30):** lizard (satır, karmaşıklık, token, parametre), ast sayımları (if, döngü, try, çağrı, derinlik vb.) ve radon Halstead metrikleri. Dosya düzeyi özellikler kullanılmaz.
- **Sonuçlar:** val ROC-AUC 0.644, PR-AUC 0.026 (rastgele 0.014). Projeler arası (leave-one-project-out) medyan ROC-AUC 0.64. En riskli %10 metot, hataların %20.7'sini içeriyor (rastgele seçimin 2.1 katı).
- **Risk skoru:** Olasılık, val setindeki dağılıma göre 0–100 yüzdeliğe çevrilir. <50 düşük, 50–79 orta, 80–94 yüksek, 95+ çok yüksek.

Modeli ve raporları yeniden üretmek için (veri `data/processed/` altında olmalı):

```powershell
python src/ml/model_kaydet.py
python src/ml/defectors_raporlari.py
python src/ml/temel_modeller.py
```

## Arayüz
Arayüz tek dosya: `frontend/index.html` (framework yok, düz HTML/CSS/JS). Yerelde backend ile aynı adresten, canlıda Vercel'den sunulur ve Render'daki API'ye bağlanır. Açık ve koyu tema vardır, telefonda da çalışır.

### Kod analizi (ana ekran)
- Python kodunu yapıştır, bir `.py` dosyasını editöre sürükle ya da **Örnekler** menüsünden hazır kod seç.
- **Analiz et** (veya `Ctrl + Enter`) sonrası her fonksiyonun satırları risk rengine boyanır, `def` satırında skor etiketi çıkar.
- Bir satıra ya da sağdaki listeden bir fonksiyona tıklayınca ayrıntılar açılır: risk skoru, model olasılığı (ortalama hatalı oran %1.4'e göre kaç kat), satır aralığı, uzunluk, karmaşıklık ve uyarılar.
- Kod analizden sonra değiştirilirse sonuçların eski olduğu uyarısı çıkar.

### Proje analizi
- Kaynak dosyaları veya projenin `.zip` arşivini yükle (`venv`, `node_modules`, `.git` atlanır; ZIP içinde ikinci bir arşiv olmamalı).
- Özet kartları: dosya, fonksiyon, skorlanan Python fonksiyonu, yüksek risk (≥ 80), karmaşıklık ≥ 10. Son ikisine tıklayınca tablo filtrelenir.
- **Fonksiyonlar** ve **Dosyalar** sekmeleri: sütuna tıklayarak sıralama, arama, hazır filtreler (yüksek risk, karmaşık, uzun, sadece Python).
- Python fonksiyonuna tıklayınca dosya Kod analizi ekranında açılır ve o fonksiyon işaretlenir. ZIP içindeki dosyalar tarayıcıda okunur, sunucuya ayrıca gönderilmez.
- **CSV indir:** tüm fonksiyonların sonuçları.

### Geçmiş
Bu tarayıcıda yapılan proje analizleri `localStorage`'da saklanır; satıra tıklayınca sonuç tablosu yeniden açılır.

### Model ve doğruluk
ROC-AUC, projeler arası ROC-AUC, en riskli %10'da yakalanan hata oranı ve PR-AUC (rastgele seçime göre kat olarak), skorun nasıl üretildiği, özellik önemleri, eşik grafiği/tablosu, LR / RF / HGB karşılaştırması ve modelin sınırlamaları.

## API uçları
| Uç | Ne yapar |
|---|---|
| `GET /api/health` | Sunucu çalışıyor mu |
| `GET /api/model-info` | Model bilgisi ve rapor sonuçları |
| `GET /api/sample?index=0` | Hazır örnek Python kodu |
| `POST /api/predict` | `{"code": "...", "filename": "kod.py"}` al, metot bazında risk, satır aralığı ve karmaşıklık döndür |
| `POST /api/analyze` | Kod dosyaları / ZIP al, statik analiz + ML risk döndür |

Otomatik test sayfası: http://127.0.0.1:8000/docs

## Sınırlar (dürüst not)
- Model yalnızca Python ile eğitildi; diğer dillerde sadece statik analiz yapılır.
- Risk skoru doğrulanmış hata olasılığı değil, göreli bir sıralamadır.
- `models/metot_risk_model.joblib` scikit-learn 1.9.1 ile kaydedildi; `requirements.txt` bu sürüme sabitlidir.
- Eski JM1 dosyaları (`models/coderisk_*.joblib`, `src/predict.py` vb.) arşiv olarak duruyor, arayüz artık kullanmıyor.
