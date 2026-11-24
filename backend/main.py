"""
CodeRiskAI - FastAPI sunucusu.

API uclari:
  GET  /api/health      -> sunucu calisiyor mu
  GET  /api/model-info  -> model bilgisi ve rapor sonuclari
  GET  /api/sample      -> Defectors test verisinden rastgele metot
  POST /api/predict     -> 27 metrikten kusur tahmini
  POST /api/analyze     -> yuklenen Python dosyalari / ZIP icin statik analiz + ML risk skoru
"""

from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    from .analyzer import SKIP_DIRS, SUPPORTED_EXTENSIONS, analyze_project
    from . import model_service
except ImportError:
    from analyzer import SKIP_DIRS, SUPPORTED_EXTENSIONS, analyze_project
    import model_service

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="CodeRiskAI API", version="0.3.0")

# Arayuz baska bir adreste yayinlanirsa da API'ye erisebilsin diye CORS acik.
# Giris/cerez kullanmadigimiz icin allow_credentials kapali.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MB = 1024 * 1024
MAX_FILE_SIZE = 25 * MB        # tek dosya
MAX_UPLOAD_SIZE = 60 * MB      # yuklenen dosyalarin toplami
MAX_EXTRACTED_SIZE = 200 * MB  # ZIP'lerden cikan dosyalarin toplami (zip bombasina karsi)
MAX_ZIP_FILES = 10000

# Windows'ta dosya adinda kullanilamayan / tehlikeli karakterler
FORBIDDEN_CHARS = '\\:<>"|?*'


# ---------------------------------------------------------------------------
# Yardimci fonksiyonlar
# ---------------------------------------------------------------------------

def copy_with_limit(source, target_path, file_name):
    """Dosyayi parca parca kopyalar. 25 MB'i gecerse hata verir.

    Dosyanin tamamini bellege almamak icin 1 MB'lik parcalarla okuyoruz.
    Kopyalanan bayt sayisini dondurur.
    """
    written = 0
    with open(target_path, "wb") as target:
        while True:
            chunk = source.read(MB)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_FILE_SIZE:
                raise HTTPException(413, f"Dosya çok büyük: {file_name} (25 MB sınırı).")
            target.write(chunk)
    return written


def is_safe_zip_path(name):
    """ZIP icindeki dosya adi guvenli mi?

    Kotu niyetli bir ZIP, "../../dosya.py" veya "C:\\Windows\\dosya.py" gibi
    adlarla gecici klasorun disina dosya yazmaya calisabilir (zip-slip).
    Bu yuzden ".." iceren, mutlak olan, ters bolu veya ":" iceren adlari reddediyoruz.
    """
    if any(char in name for char in FORBIDDEN_CHARS):
        return False
    path = PurePosixPath(name)
    if path.is_absolute():
        return False
    return ".." not in path.parts


def extract_zip(zip_path, target_folder):
    """ZIP icindeki desteklenen kod dosyalarini guvenli sekilde cikarir.

    Cikarilan dosya sayisini dondurur.
    """
    file_count = 0
    extracted_size = 0

    with ZipFile(zip_path) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
        if len(entries) > MAX_ZIP_FILES:
            raise HTTPException(413, "ZIP içinde çok fazla dosya var.")

        for entry in entries:
            path = PurePosixPath(entry.filename)
            if not is_safe_zip_path(entry.filename):
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue

            target_path = target_folder.joinpath(*path.parts)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source:
                extracted_size += copy_with_limit(source, target_path, entry.filename)

            # ZIP icindeki boyut bilgisine guvenmiyoruz; gercekte cikan boyutu sayiyoruz
            if extracted_size > MAX_EXTRACTED_SIZE:
                raise HTTPException(413, "ZIP içeriği açıldığında 200 MB sınırını aşıyor.")
            file_count += 1

    return file_count


# ---------------------------------------------------------------------------
# API uclari
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "CodeRiskAI API"}


@app.get("/api/model-info")
def model_info():
    try:
        return model_service.get_model_info()
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))


@app.get("/api/sample")
def sample():
    try:
        return model_service.get_sample()
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))


@app.post("/api/predict")
def predict(metrics: dict = Body(...)):
    try:
        return model_service.predict(metrics)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error))
    except ValueError as error:
        raise HTTPException(422, str(error))


# Not: "async def" degil "def" kullaniyoruz. Boylece FastAPI bu fonksiyonu
# ayri bir thread'de calistirir ve uzun suren analiz diger istekleri bekletmez.
@app.post("/api/analyze")
def analyze(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "En az bir Python (.py) dosyası veya .zip yükle.")

    with TemporaryDirectory(prefix="coderiskai-") as temp_dir:
        project_folder = Path(temp_dir) / "project"
        project_folder.mkdir()
        uploaded_size = 0
        source_count = 0

        for index, upload in enumerate(files):
            # Kullanicinin gonderdigi addan sadece dosya adini al (klasor kismini at)
            file_name = PurePosixPath((upload.filename or "upload").replace("\\", "/")).name
            for char in FORBIDDEN_CHARS:
                file_name = file_name.replace(char, "_")
            file_name = file_name or "upload"
            extension = Path(file_name).suffix.lower()

            if extension in SUPPORTED_EXTENSIONS:
                folder = project_folder / f"yuklenen_{index}"
                folder.mkdir()
                uploaded_size += copy_with_limit(upload.file, folder / file_name, file_name)
                source_count += 1

            elif extension == ".zip":
                zip_path = Path(temp_dir) / f"upload_{index}.zip"
                uploaded_size += copy_with_limit(upload.file, zip_path, file_name)
                try:
                    source_count += extract_zip(zip_path, project_folder / f"zip_{index}")
                except BadZipFile:
                    raise HTTPException(400, f"Geçersiz ZIP dosyası: {file_name}")

            else:
                raise HTTPException(400, f"Desteklenmeyen dosya: {file_name}. Python (.py) dosyası veya .zip yükle.")

            if uploaded_size > MAX_UPLOAD_SIZE:
                raise HTTPException(413, "Toplam yükleme 60 MB sınırını aşıyor.")

        if source_count == 0:
            raise HTTPException(400, "Yüklenen içerikte Python (.py) dosyası bulunamadı.")

        result = analyze_project(project_folder)

    # Kullaniciya ic klasor adlarini (yuklenen_0/, zip_0/) gosterme
    for item in result["files"] + result["methods"]:
        item["file"] = item["file"].split("/", 1)[-1]
    return result


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")
