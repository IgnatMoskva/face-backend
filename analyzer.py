import base64
import io
import json
import os
import time

import requests
from PIL import Image


class AnalyzerError(Exception):
    pass


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

_default_models = "gemini-3.7-flash,gemini-3.5-flash,gemini-3.0-flash,gemini-2.5-flash,gemini-2.0-flash"
_env_model = os.getenv("GEMINI_MODEL", "").strip()
MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", _default_models).split(",") if m.strip()]
if _env_model and _env_model not in MODELS:
    MODELS.insert(0, _env_model)

PROMPT = """You are a strict forensic anthropometrist. You measure facial proportions from a photo and score them harshly and honestly. No politeness, no inflation, no compliments.

CALIBRATION (follow exactly):
1-2: severe facial disproportions
3-4: clearly below average
5: slightly below average (MOST ordinary people belong here)
6: average
7: above average, already good-looking
8: very handsome / beautiful
9-10: elite model-level face (extremely rare, almost never give)
The default score for a random person must be 4-5. Give 7+ only for obviously exceptional geometry. Never inflate to be nice.

MEASURE THESE RATIOS (estimate from pixels, as precisely as possible):
face_ratio = face height (hairline to chin) / face width (cheek to cheek). Ideal 1.30-1.50.
eye_symmetry = similarity of left and right eye size and shape, 0-1.
eye_spacing = distance between eye centers / face width. Ideal 0.40-0.46.
nose_eye_ratio = nose width / distance between inner eye corners. Ideal 0.90-1.10.
mouth_nose_ratio = mouth width / nose width. Ideal 1.40-1.70.
thirds_balance = equality of the three vertical face thirds, 0-1.
jaw_symmetry = similarity of left and right jaw halves, 0-1.

For each ratio also give a sub-score 1-10 (10 = exactly ideal).

Analyze ONLY geometry. Ignore hair, makeup, clothes, age, beard.

Return STRICTLY this JSON and nothing else:
{
  "face_detected": true,
  "score": number 1-10,
  "metrics": {
    "face_ratio": number,
    "eye_symmetry": number,
    "eye_spacing": number,
    "nose_eye_ratio": number,
    "mouth_nose_ratio": number,
    "thirds_balance": number,
    "jaw_symmetry": number
  },
  "metric_scores": {
    "face_ratio": number 1-10,
    "eye_symmetry": number 1-10,
    "eye_spacing": number 1-10,
    "nose_eye_ratio": number 1-10,
    "mouth_nose_ratio": number 1-10,
    "thirds_balance": number 1-10,
    "jaw_symmetry": number 1-10
  },
  "strong_zones": [1-3 short strings in Russian],
  "growth_zones": [1-3 short strings in Russian],
  "advice": [3-4 concrete advice strings in Russian]
}

If no face or multiple faces - return "face_detected": false.
If you give a score higher than the real one - the answer will be rejected.
Zone names in Russian, short: "симметрия глаз", "пропорции лица", "зона носа", "зона рта", "трети лица", "линия челюсти", "посадка глаз"."""


def _to_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clean_json_text(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    return text.strip()


def _prepare_image(image_path: str):
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            w, h = img.size
            if max(w, h) > 1024:
                scale = 1024 / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return "image/jpeg", base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        with open(image_path, "rb") as f:
            return "image/jpeg", base64.b64encode(f.read()).decode("utf-8")


def analyze_image(image_path: str) -> dict:
    if not GEMINI_API_KEY:
        raise AnalyzerError("На сервере не настроен GEMINI_API_KEY.")

    mime, b64 = _prepare_image(image_path)

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": PROMPT},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.3,
            "response_mime_type": "application/json",
        },
    }

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json",
    }

    resp = None
    last_error = ""
    for model in MODELS:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            + model
            + ":generateContent"
        )
        for attempt in range(2):
            try:
                r = requests.post(url, json=payload, headers=headers, timeout=90)
            except requests.RequestException as e:
                last_error = f"Не удалось связаться с Gemini: {e}"
                time.sleep(2)
                continue

            if r.status_code == 200:
                resp = r
                break

            last_error = f"Ошибка Gemini API ({r.status_code}) на модели {model}."

            if r.status_code == 404:
                break
            if r.status_code not in (429, 500, 503):
                break
            time.sleep(20 if r.status_code == 429 else 3)
        if resp is not None:
            break

    if resp is None:
        raise AnalyzerError(last_error or "Неизвестная ошибка.")

    try:
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        result = json.loads(_clean_json_text(text))
    except Exception:
        raise AnalyzerError("Gemini вернул неожиданный ответ.")

    if not result.get("face_detected", True):
        raise AnalyzerError("Не удалось найти лицо. Попробуй другое фото.")

    metric_keys = [
        "face_ratio", "eye_symmetry", "eye_spacing", "nose_eye_ratio",
        "mouth_nose_ratio", "thirds_balance", "jaw_symmetry",
    ]
    defaults = {
        "face_ratio": 1.4, "eye_symmetry": 0.9, "eye_spacing": 0.43,
        "nose_eye_ratio": 1.0, "mouth_nose_ratio": 1.55,
        "thirds_balance": 0.85, "jaw_symmetry": 0.9,
    }

    metrics_in = result.get("metrics") or {}
    scores_in = result.get("metric_scores") or {}

    metrics = {k: round(_to_float(metrics_in.get(k), defaults[k]), 3) for k in metric_keys}
    metric_scores = {k: round(max(1.0, min(10.0, _to_float(scores_in.get(k), 5.0))), 1) for k in metric_keys}

    return {
        "ok": True,
        "score": round(max(1.0, min(10.0, _to_float(result.get("score"), 5.0))), 1),
        "metrics": metrics,
        "metric_scores": metric_scores,
        "strong_zones": result.get("strong_zones") or ["пропорции лица"],
        "growth_zones": result.get("growth_zones") or [],
        "advice": result.get("advice") or ["Делай фото при ровном фронтальном свете."],
        "error": None,
    }
