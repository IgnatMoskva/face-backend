import os
import tempfile

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import sys
print("=" * 50)
print("Python:", sys.version)
try:
    import numpy
    print("NumPy:", numpy.__version__)
except: pass
try:
    import mediapipe
    print("MediaPipe:", mediapipe.__version__)
    print("Has solutions:", hasattr(mediapipe, 'solutions'))
except: pass
print("=" * 50)

from analyzer import analyze_image, AnalyzerError


app = FastAPI(title="Face Analysis Backend")

# Для разработки разрешаем запросы отовсюду.
# В продакшене лучше указать только свой домен Mini App.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


MAX_FILE_SIZE = 15 * 1024 * 1024  # 15 MB

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


@app.get("/")
def health_check():
    return {
        "ok": True,
        "service": "face-analysis-backend"
    }


@app.get("/health")
def health():
    return {
        "ok": True
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Принимает фото, анализирует лицо и возвращает JSON.
    """

    try:
        contents = await file.read()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "error": "Не удалось прочитать файл."
            }
        )

    if len(contents) == 0:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "error": "Файл пустой."
            }
        )

    if len(contents) > MAX_FILE_SIZE:
        return JSONResponse(
            status_code=413,
            content={
                "ok": False,
                "error": "Файл слишком большой. Максимум 15 МБ."
            }
        )

    filename = file.filename or "photo.jpg"
    suffix = os.path.splitext(filename)[1].lower() or ".jpg"
    content_type = file.content_type or ""

    if suffix not in ALLOWED_EXTENSIONS and not content_type.startswith("image/"):
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "error": "Можно загружать только изображения."
            }
        )

    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(contents)
            tmp_path = tmp_file.name

        result = analyze_image(tmp_path)

        return JSONResponse(
            status_code=200,
            content=result
        )

    except AnalyzerError as error:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "error": str(error)
            }
        )

    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error": f"Ошибка сервера: {str(error)}"
            }
        )

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
