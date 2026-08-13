import random

class AnalyzerError(Exception):
    """
    Ошибка анализа лица.
    """
    pass

def analyze_image(image_path: str) -> dict:
    """
    Тестовая заглушка. Просто возвращает случайные красивые цифры.
    """
    return {
        "ok": True,
        "score": round(random.uniform(6.5, 9.5), 1),
        "metrics": {
            "eye_symmetry": round(random.uniform(0.85, 0.99), 3),
            "face_ratio": round(random.uniform(1.2, 1.6), 3),
            "mouth_ratio": round(random.uniform(0.4, 0.5), 3),
            "nose_ratio": round(random.uniform(0.3, 0.4), 3),
            "thirds_balance": round(random.uniform(0.8, 0.95), 3),
        },
        "strong_zones": ["симметрия глаз", "пропорции лица"],
        "growth_zones": ["зона носа"],
        "advice": [
            "Это тестовый ответ от сервера.",
            "Связка Mini App и Backend работает отлично!",
            "Позже здесь появится настоящий анализ через MediaPipe."
        ],
        "error": None
    }