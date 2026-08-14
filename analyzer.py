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

_default_models = "gemini-3.7-flash,gemini-3.5-flash,gemini-3.0-flash,gemini-2.5-flash"
_env_model = os.getenv("GEMINI_MODEL", "").strip()
MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", _default_models).split(",") if m.strip()]
if _env_model and _env_model not in MODELS:
    MODELS.insert(0, _env_model)

PROMPT = """You are a strict forensic anthropometrist and harsh appearance analyst (looksmaxxing terminology). Analyze the face on the photo with maximum honesty. No politeness, no inflation, no compliments.

CALIBRATION (follow exactly):
1-2: severe disproportions
3-4: clearly below average
4-5: ordinary person (MOST people belong here)
6: above average
7: good-looking
8: very handsome / beautiful
9-10: elite model-level (almost never give)
Overall score for a random person must be 3.5-4.5. Never inflate.

Estimate all values from pixels as precisely as possible.

Return STRICTLY this JSON and nothing else:
{
  "face_detected": true,
  "photo_quality": {"score": number 0-100, "comment": "one sentence in Russian: is the photo suitable (angle, light, face size)"},
  "score": number 1-10,
  "summary": "2-3 sentences in Russian: harsh personalized verdict for THIS specific face, mention 2-3 concrete visible features",
  "measurements": {
    "canthal_tilt": number signed degrees (-5..+8),
    "gonial_angle": number 110-160,
    "symmetry": number 70-99,
    "thirds_balance": number 70-99,
    "width_height": number 1.2-1.7,
    "jaw_cheek": number 0.6-1.1,
    "eye_openness": number 0.2-0.5,
    "nose_width": number 0.25-0.45,
    "nose_length": number 0.25-0.45,
    "nose_shape": number 1.0-1.6,
    "lip_height": number 0.15-0.35,
    "mouth_width": number 0.3-0.55,
    "eye_spacing": number 0.9-1.3,
    "forehead_height": number 0.25-0.45,
    "philtrum": number 0.2-0.45
  },
  "details": {
    "canthal_tilt": number 1-10,
    "eye_set": number 1-10,
    "jawline": number 1-10,
    "gonial": number 1-10,
    "zygomatic": number 1-10,
    "chin_projection": number 1-10,
    "nose_harmony": number 1-10,
    "symmetry_face": number 1-10,
    "skin_quality": number 1-10,
    "face_proportions": number 1-10
  },
  "strong_zones": [ {"emoji": "one emoji", "title": "short in Russian", "text": "1-2 honest sentences in Russian"}, 2 items ],
  "growth_zones": [ {"emoji": "one emoji", "title": "short in Russian", "text": "1-2 honest sentences in Russian"}, 3 items ]
}

Rules:
- If no face or multiple faces - "face_detected": false.
- Analyze ONLY geometry and condition: symmetry, canthal tilt, gonial angle, jaw, cheekbones, nose, lips, skin, hairstyle suitability, neck.
- If you give a score higher than the real one - the answer will be rejected. Be harsh like a scientific reviewer."""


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


def _zones_list(raw, limit):
    out = []
    if isinstance(raw, list):
        for z in raw[:limit]:
            if isinstance(z, dict):
                title = str(z.get("title", "")).strip()
                if not title:
                    continue
                out.append({
                    "emoji": str(z.get("emoji", "•")).strip()[:4] or "•",
                    "title": title[:60],
                    "text": str(z.get("text", "")).strip()[:300],
                })
    return out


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

    m_def = {
        "canthal_tilt": 2.0, "gonial_angle": 130.0, "symmetry": 90.0,
        "thirds_balance": 88.0, "width_height": 1.4, "jaw_cheek": 0.85,
        "eye_openness": 0.35, "nose_width": 0.32, "nose_length": 0.33,
        "nose_shape": 1.2, "lip_height": 0.22, "mouth_width": 0.42,
        "eye_spacing": 1.0, "forehead_height": 0.33, "philtrum": 0.3,
    }
    d_def = {
        "canthal_tilt": 5.0, "eye_set": 5.0, "jawline": 5.0, "gonial": 5.0,
        "zygomatic": 5.0, "chin_projection": 5.0, "nose_harmony": 5.0,
        "symmetry_face": 5.0, "skin_quality": 5.0, "face_proportions": 5.0,
    }

    m_in = result.get("measurements") or {}
    d_in = result.get("details") or {}

    measurements = {k: round(_to_float(m_in.get(k), v), 2) for k, v in m_def.items()}
    details = {k: round(max(1.0, min(10.0, _to_float(d_in.get(k), v))), 1) for k, v in d_def.items()}

    pq = result.get("photo_quality") or {}

    return {
        "ok": True,
        "score": round(max(1.0, min(10.0, _to_float(result.get("score"), 5.0))), 1),
        "summary": str(result.get("summary", "")).strip()[:600],
        "photo_quality": {
            "score": round(max(0.0, min(100.0, _to_float(pq.get("score"), 80.0))), 0),
            "comment": str(pq.get("comment", "Снимок подходит для анализа.")).strip()[:220],
        },
        "measurements": measurements,
        "details": details,
        "strong_zones": _zones_list(result.get("strong_zones"), 3),
        "growth_zones": _zones_list(result.get("growth_zones"), 4),
        "error": None,
    }
