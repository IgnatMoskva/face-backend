import cv2
import mediapipe as mp
import numpy as np


mp_face_mesh = mp.solutions.face_mesh


class AnalyzerError(Exception):
    """Ошибка анализа лица."""
    pass


# Индексы точек MediaPipe Face Mesh
FOREHEAD = 10
LEFT_BROW = 105
RIGHT_BROW = 334
NOSE_BASE = 1
CHIN = 152

LEFT_CHEEK = 234
RIGHT_CHEEK = 454

LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
RIGHT_EYE_OUTER = 263
RIGHT_EYE_INNER = 362

MOUTH_LEFT = 61
MOUTH_RIGHT = 291

NOSE_LEFT = 129
NOSE_RIGHT = 358


def _clamp(value: float, min_v: float, max_v: float) -> float:
    return max(min_v, min(max_v, value))


def _range_score(value: float, min_ok: float, max_ok: float, ideal: float) -> float:
    """Оценивает метрику от 1 до 10 в зависимости от отклонения от идеала."""
    if min_ok <= value <= max_ok:
        max_dist = max(abs(ideal - min_ok), abs(max_ok - ideal), 1e-6)
        dist = abs(value - ideal)
        return _clamp(8.0 + 2.0 * (1.0 - min(dist / max_dist, 1.0)), 1.0, 10.0)

    dist = min(abs(value - min_ok), abs(value - max_ok))
    width = max(max_ok - min_ok, 1e-6)
    return _clamp(8.0 - (dist / width) * 7.0, 1.0, 10.0)


def analyze_image(image_path: str) -> dict:
    image = cv2.imread(image_path)
    if image is None:
        raise AnalyzerError("Не удалось прочитать изображение.")

    h, w, _ = image.shape
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5
    ) as face_mesh:

        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            raise AnalyzerError("Не удалось найти лицо. Попробуй другое фото.")

        lm = results.multi_face_landmarks[0].landmark

        def pt(i):
            return np.array([lm[i].x * w, lm[i].y * h], dtype=float)

        def dist(a, b):
            return float(np.linalg.norm(pt(a) - pt(b)))

        try:
            eye_left = dist(LEFT_EYE_OUTER, LEFT_EYE_INNER)
            eye_right = dist(RIGHT_EYE_OUTER, RIGHT_EYE_INNER)
            face_width = dist(LEFT_CHEEK, RIGHT_CHEEK)
            face_height = dist(FOREHEAD, CHIN)
            mouth_width = dist(MOUTH_LEFT, MOUTH_RIGHT)
            nose_width = dist(NOSE_LEFT, NOSE_RIGHT)
        except Exception:
            raise AnalyzerError("Не удалось обработать точки лица.")

        if face_width <= 0 or face_height <= 0:
            raise AnalyzerError("Слишком маленькое лицо на фото.")

        # Метрики
        eye_symmetry = min(eye_left, eye_right) / max(eye_left, eye_right)
        face_ratio = face_height / face_width
        mouth_ratio = mouth_width / face_width
        nose_ratio = nose_width / face_width

        # Трети лица
        brow_y = (lm[LEFT_BROW].y + lm[RIGHT_BROW].y) / 2.0 * h
        top_y = lm[FOREHEAD].y * h
        nose_y = lm[NOSE_BASE].y * h
        chin_y = lm[CHIN].y * h

        t1 = max(brow_y - top_y, 0.0)
        t2 = max(nose_y - brow_y, 0.0)
        t3 = max(chin_y - nose_y, 0.0)
        thirds = [t1, t2, t3]
        thirds_balance = (min(thirds) / max(thirds)) if max(thirds) > 0 else 0.0

        # Оценка каждой зоны
        scores = {
            "eye_symmetry": _range_score(eye_symmetry, 0.90, 1.0, 1.0),
            "face_ratio": _range_score(face_ratio, 1.25, 1.65, 1.45),
            "mouth_ratio": _range_score(mouth_ratio, 0.42, 0.55, 0.48),
            "nose_ratio": _range_score(nose_ratio, 0.30, 0.42, 0.36),
            "thirds_balance": _range_score(thirds_balance, 0.78, 1.0, 1.0),
        }

        # Общая оценка
        overall = (
            scores["eye_symmetry"] * 0.25 +
            scores["face_ratio"] * 0.20 +
            scores["mouth_ratio"] * 0.20 +
            scores["nose_ratio"] * 0.15 +
            scores["thirds_balance"] * 0.20
        )
        overall = round(_clamp(overall, 1.0, 10.0), 1)

        labels = {
            "eye_symmetry": "симметрия глаз",
            "face_ratio": "пропорции лица",
            "mouth_ratio": "зона рта",
            "nose_ratio": "зона носа",
            "thirds_balance": "вертикальные трети лица",
        }

        items = [(labels[k], v) for k, v in scores.items()]

        strong_zones = [lbl for lbl, s in items if s >= 8.2]
        growth_zones = [lbl for lbl, s in items if s <= 6.8]

        if not strong_zones:
            strong_zones = [max(items, key=lambda x: x[1])[0]]
        if not growth_zones:
            weakest = min(items, key=lambda x: x[1])
            if weakest[1] < 9.0:
                growth_zones = [weakest[0]]

        advice_map = {
            "симметрия глаз": "Делай фото прямо перед камерой, без наклона головы, при ровном свете.",
            "пропорции лица": "Причёска с объёмом по бокам визуально балансирует пропорции лица.",
            "зона рта": "Нейтральное выражение лица или лёгкая улыбка улучшают восприятие этой зоны.",
            "зона носа": "Фронтальный свет и ровный ракурс визуально смягчают эту зону.",
            "вертикальные трети лица": "Форма бровей и объём причёски помогают сбалансировать трети лица.",
        }

        advice = []
        for zone in growth_zones:
            if zone in advice_map:
                advice.append(advice_map[zone])

        generic = [
            "Базовый уход за кожей (очищение, увлажнение, SPF) делает лицо свежее.",
            "Сон 7–8 часов сильно влияет на отёки и общий вид лица.",
            "Правильный свет (мягкий, фронтальный) улучшает любое фото.",
        ]
        for g in generic:
            if len(advice) >= 4:
                break
            if g not in advice:
                advice.append(g)

        return {
            "ok": True,
            "score": overall,
            "metrics": {
                "eye_symmetry": round(eye_symmetry, 3),
                "face_ratio": round(face_ratio, 3),
                "mouth_ratio": round(mouth_ratio, 3),
                "nose_ratio": round(nose_ratio, 3),
                "thirds_balance": round(thirds_balance, 3),
            },
            "strong_zones": strong_zones,
            "growth_zones": growth_zones,
            "advice": advice,
            "error": None
        }
