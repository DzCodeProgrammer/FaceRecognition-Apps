# FaceRecognition App

Project ini adalah aplikasi pengenalan wajah sederhana yang berada di folder kerja.

**Fitur singkat**
- Mendeteksi dan mengenali wajah menggunakan library Python (mis. `face_recognition`).
- Struktur data minimal ada di `data/` dan `dataset/`.

**Prasyarat**
- Python 3.8+ (direkomendasikan 3.10)
- virtualenv (opsional tetapi disarankan)

**Instalasi (Windows PowerShell)**
```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Jika Anda tidak memiliki `requirements.txt`, install dependensi utama yang biasa dipakai:
```
pip install face_recognition opencv-python numpy
```

**Menjalankan aplikasi**
```
venv\Scripts\Activate.ps1
python main.py
```

**Struktur penting**
- `main.py` — entrypoint utama
- `face_recog.py`, `analysis.py`, `database.py` — modul aplikasi
- `data/known_faces/` — tempat menyimpan wajah yang dikenal

Catatan: Hindari menyertakan file besar (dataset, model) ke repo; simpan di luar repo atau gunakan Git LFS.

**Kontribusi**
- Buat issue atau pull request untuk perbaikan/fitur.

**License**
File `LICENSE` berisi lisensi MIT.
