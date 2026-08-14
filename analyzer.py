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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.7-flash")
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    + GEMINI_MODEL
    + ":generateContent"
)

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
            return "image/jpeg", base64.b64encode(f.read()).decode
