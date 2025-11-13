import os, pickle, time, numpy as np
from typing import List, Optional

DATA_DIR = "data"
KNOWN_DIR = os.path.join(DATA_DIR, "known_faces")
ENC_PATH = os.path.join(DATA_DIR, "encodings.pkl")

def _ensure_dirs():
    os.makedirs(KNOWN_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

# cek library
USE_FR, USE_DEEPFACE = False, False
try:
    import face_recognition
    USE_FR = True
except ImportError:
    pass

try:
    from deepface import DeepFace
    USE_DEEPFACE = True
except ImportError:
    pass


def build_encodings(force=False):
    _ensure_dirs()
    if os.path.exists(ENC_PATH) and not force:
        try:
            with open(ENC_PATH, "rb") as f:
                return pickle.load(f)
        except:
            pass

    encodings, names = [], []
    for fn in os.listdir(KNOWN_DIR):
        if not fn.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        path = os.path.join(KNOWN_DIR, fn)
        name = os.path.splitext(fn)[0]

        if USE_FR:
            img = face_recognition.load_image_file(path)
            face_encs = face_recognition.face_encodings(img)
            if face_encs:
                encodings.append(face_encs[0])
                names.append(name)
        elif USE_DEEPFACE:
            emb = DeepFace.represent(img_path=path, model_name="Facenet", enforce_detection=False)
            if emb:
                vec = emb[0].get("embedding") if isinstance(emb, list) else emb
                encodings.append(vec)
                names.append(name)

    data = {"encodings": encodings, "names": names}
    with open(ENC_PATH, "wb") as f:
        pickle.dump(data, f)
    return data


def load_encodings():
    if os.path.exists(ENC_PATH):
        with open(ENC_PATH, "rb") as f:
            return pickle.load(f)
    return build_encodings()


def add_user_images(name: str, images: List[str]) -> bool:
    _ensure_dirs()
    timestamp = int(time.time())
    for i, img_path in enumerate(images):
        ext = os.path.splitext(img_path)[1] or ".jpg"
        dest = os.path.join(KNOWN_DIR, f"{name}_{timestamp}_{i}{ext}")
        with open(img_path, "rb") as src, open(dest, "wb") as dst:
            dst.write(src.read())
    build_encodings(force=True)
    return True


def match_face(face_encoding, threshold=0.5) -> Optional[str]:
    data = load_encodings()
    if not data["encodings"]:
        return None
    encs, names = data["encodings"], data["names"]

    if USE_FR:
        import face_recognition
        distances = face_recognition.face_distance(encs, face_encoding)
        best_idx = np.argmin(distances)
        if distances[best_idx] <= threshold:
            return names[best_idx]
    elif USE_DEEPFACE:
        def cosine(a, b):
            a, b = np.array(a), np.array(b)
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
        sims = [cosine(face_encoding, e) for e in encs]
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= 0.5:
            return names[best_idx]
    return None


def encode_image(img_bgr):
    if USE_FR:
        rgb = img_bgr[:, :, ::-1]
        locs = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, locs)
        return encs[0] if encs else None
    elif USE_DEEPFACE:
        import tempfile, cv2
        fd, tmp = tempfile.mkstemp(suffix=".jpg")
        cv2.imwrite(tmp, img_bgr)
        emb = DeepFace.represent(img_path=tmp, model_name="Facenet", enforce_detection=False)
        os.close(fd); os.remove(tmp)
        if emb and isinstance(emb, list):
            return emb[0].get("embedding")
        return emb
    return None
