# CodeRiskAI

Yazılım kodundaki hata riskini analiz eden proje: **Defectors** veri setindeki gerçek Python projelerinden metot düzeyinde eğitilmiş HistGradientBoosting modeli + kod karmaşıklığı analizi + web arayüzü.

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
- **Sonuçlar:** val ROC-AUC 0.644, PR-AUC 0.026 (rastgele 0.014). Projeler arası (leave-one-project-out) medyan ROC-AUC 0.64.
- **Risk skoru:** Olasılık, val setindeki dağılıma göre 0–100 yüzdeliğe çevrilir. <50 düşük, 50–79 orta, 80–94 yüksek, 95+ çok yüksek.

Modeli ve raporları yeniden üretmek için (veri `data/processed/` altında olmalı):

```powershell
python src/ml/model_kaydet.py
python src/ml/defectors_raporlari.py
python src/ml/temel_modeller.py
```

## Arayüz sayfaları
- **Genel Bakış:** ROC-AUC, projeler arası ROC, PR-AUC, özellik önemleri, risk eşiği tablosu ve LR / RF / HGB karşılaştırması.
- **Kod Analizi:** Kod dosyaları veya `.zip` proje arşivi yükle. Karmaşıklık ve uzun/karmaşık metot uyarıları tüm dillerde (lizard); ML risk skoru ve "en riskli metotlar" listesi Python dosyalarında.
- **Raporlar:** Bu tarayıcıda yapılan analizlerin özeti (yerel olarak saklanır).
- **Model ve Tahmin:** Python kodu yapıştır, her metodun risk skorunu gör.

## API uçları
| Uç | Ne yapar |
|---|---|
| `GET /api/health` | Sunucu çalışıyor mu |
| `GET /api/model-info` | Model bilgisi ve rapor sonuçları |
| `GET /api/sample?index=0` | Hazır örnek Python kodu |
| `POST /api/predict` | `{"code": "..."}` al, metot bazında risk döndür |
| `POST /api/analyze` | Kod dosyaları / ZIP al, statik analiz + ML risk döndür |

Otomatik test sayfası: http://127.0.0.1:8000/docs

## Sınırlar (dürüst not)
- Model yalnızca Python ile eğitildi; diğer dillerde sadece statik analiz yapılır.
- Risk skoru doğrulanmış hata olasılığı değil, göreli bir sıralamadır.
- `models/metot_risk_model.joblib` scikit-learn 1.9.1 ile kaydedildi; `requirements.txt` bu sürüme sabitlidir.
- Eski JM1 dosyaları (`models/coderisk_*.joblib`, `src/predict.py` vb.) arşiv olarak duruyor, arayüz artık kullanmıyor.
