from deepface import DeepFace
import numpy as np
import cv2

# FER (pastikan versi >=25.0.0)
try:
    from fer import FER
    _emotion_detector = FER(mtcnn=True)
except Exception:
    _emotion_detector = None

def analyze_frame(frame_bgr):
    """
    Returns a dict: {age, gender, emotion (top label), emotion_scores (dict)}
    """
    result = {"age": None, "gender": None, "emotion": None, "emotion_scores": {}}

    # 1️⃣ Coba pakai DeepFace (lebih lengkap)
    try:
        analysis = DeepFace.analyze(
            frame_bgr,
            actions=['age', 'gender', 'emotion'],
            enforce_detection=False,
            prog_bar=False
        )
        if isinstance(analysis, list):
            analysis = analysis[0]

        result["age"] = analysis.get("age")
        result["gender"] = analysis.get("gender")

        emotion = analysis.get("emotion")
        if isinstance(emotion, dict):
            top = max(emotion.items(), key=lambda x: x[1])
            result["emotion"] = top[0]
            result["emotion_scores"] = emotion
        return result

    except Exception as e:
        print("[DeepFace] Fallback to FER due to:", e)

    # 2️⃣ Fallback ke FER kalau DeepFace gagal
    if _emotion_detector is not None:
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detected = _emotion_detector.detect_emotions(rgb)
            if detected:
                emotions = detected[0]["emotions"]
                result["emotion_scores"] = emotions
                result["emotion"] = max(emotions.items(), key=lambda x: x[1])[0]
        except Exception as e2:
            print("[FER] Emotion detection failed:", e2)

    return result
