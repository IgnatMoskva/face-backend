import base64
import json
import os

import requests


class AnalyzerError(Exception):
    """Ошибка анализа лица."""
    pass


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    + GEMINI_MODEL
    + ":generateContent"
)

MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

PROMPT = """You are a strict scientific expert in anthropometry and golden ratio of the face.
Your task is to give MAXIMUM HONEST and objective evaluation of facial proportions.
Do not be polite. Do not be afraid of low scores. Evaluate like a scientist, not like a friend.

Scoring criteria (points):
9-10: ideal proportions, model face, golden ratio
7-8: attractive face with small deviations
5-6: average face, noticeable asymmetry or disproportions
3-4: serious violations of proportions
1-2: strong disproportions

Analyze ONLY proportions and geometry of the face:
- Symmetry (left/right half)
- Width to height ratio (ideal 1:1.618)
- Facial thirds (forehead/nose/chin should be equal)
- Position of eyes, nose, mouth
- DO NOT evaluate hairstyle, makeup, clothes, age

Return STRICTLY JSON without explanations:

{
  "face_detected": true,
  "score": number from 1 to 10 (BE STRICT, most people are 4-6),
  "metrics": {
    "eye_symmetry": 0-1,
    "face_ratio": number,
    "mouth_ratio": number,
    "nose_ratio": number,
    "thirds_balance": 0-1
  },
  "strong_zones": ["strong zone 1", "strong zone 2"],
  "growth_zones": ["problem zone 1", "problem zone 2"],
  "advice": ["concrete advice 1", "concrete advice 2", "concrete advice 3"]
}

If face is not detected - return "face_detected": false.
Be objective. Average person = 5/10.
If you give score higher than real - answer will be rejected. Be strict like scientific reviewer.
Write strong_zones, growth_zones and advice in Russian language.
"""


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


def analyze_image(image_path: str) -> dict:
    if not GEMINI_API_KEY:
        raise AnalyzerError("На сервере не настроен GEMINI_API_KEY.")

    ext = os.path.splitext(image_path)[1].lower()
    mime = MIME_TYPES.get(ext, "image/jpeg")

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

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
            "temperature": 0.4,
            "response_mime_type": "application/json",
        },
    }

    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(GEMINI_URL, json=payload, headers=headers, timeout=60)
    except requests.RequestException as e:
        raise AnalyzerError(f"Не удалось связаться с Gemini: {e}")

    if resp.status_code != 200:
        raise AnalyzerError(f"Ошибка Gemini API ({resp.status_code}).")

    try:
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        result = json.loads(_clean_json_text(text))
    except Exception:
        raise AnalyzerError("Gemini вернул неожиданный ответ.")

    if not result.get("face_detected", True):
        raise AnalyzerError("Не удалось найти лицо. Попробуй другое фото.")

    metrics = result.get("metrics") or {}

    return {
        "ok": True,
        "score": round(max(1.0, min(10.0, _to_float(result.get("score"), 5.0))), 1),
        "metrics": {
            "eye_symmetry": round(_to_float(metrics.get("eye_symmetry"), 0.9), 3),
            "face_ratio": round(_to_float(metrics.get("face_ratio"), 1.4), 3),
            "mouth_ratio": round(_to_float(metrics.get("mouth_ratio"), 0.47), 3),
            "nose_ratio": round(_to_float(metrics.get("nose_ratio"), 0.35), 3),
            "thirds_balance": round(_to_float(metrics.get("thirds_balance"), 0.85), 3),
        },
        "strong_zones": result.get("strong_zones") or ["пропорции лица"],
        "growth_zones": result.get("growth_zones") or [],
        "advice": result.get("advice") or ["Делай фото при ровном фронтальном свете."],
        "error": None,
    }
