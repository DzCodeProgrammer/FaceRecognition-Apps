# main.py
import os
import threading
import time
import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
from face_recog import encode_image, match_face, add_user_images, build_encodings
from analysis import analyze_frame
from database import add_user, get_user_by_name

# --- Setup tampilan ---
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


# === Camera thread: auto-detect camera index, stable read ===
class CameraThread(threading.Thread):
    def __init__(self, callback_frame):
        super().__init__(daemon=True)
        self.callback_frame = callback_frame
        self.cap = None
        self.running = True
        self._init_camera()

    def _init_camera(self):
        # coba index 0..4, pake CAP_DSHOW di Windows agar lebih stabil
        for i in range(5):
            try:
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            except Exception:
                cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"✅ Kamera aktif di index {i}")
                self.cap = cap
                return
        print("❌ Tidak dapat membuka kamera (index 0..4).")

    def run(self):
        if not self.cap or not self.cap.isOpened():
            print("⚠️ Kamera tidak tersedia, thread berhenti.")
            return
        while self.running:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                # debug: print sekali setiap beberapa detik
                # print("⚠️ Gagal membaca frame dari kamera")
                time.sleep(0.05)
                continue
            # kirim frame (BGR) ke callback GUI
            try:
                self.callback_frame(frame)
            except Exception as e:
                print("Error callback_frame:", e)
            time.sleep(0.02)  # ~50 FPS loop, actual depends on camera

        # release saat berhenti
        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
                print("🛑 Kamera dilepas.")
        except Exception as e:
            print("Error saat merilis kamera:", e)

    def stop(self):
        self.running = False


# === MAIN APP ===
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Advanced Face Recognition")
        self.geometry("980x640")

        # left: camera
        self.frame_left = ctk.CTkFrame(self, width=660, height=500)
        self.frame_left.pack(side="left", padx=10, pady=10)
        self.cam_label = ctk.CTkLabel(self.frame_left, text="")
        self.cam_label.pack()

        # right: controls
        self.frame_right = ctk.CTkFrame(self, width=300)
        self.frame_right.pack(side="right", fill="y", padx=10, pady=10)

        self.name_entry = ctk.CTkEntry(self.frame_right, placeholder_text="Nama untuk register")
        self.name_entry.pack(pady=10)

        self.btn_capture = ctk.CTkButton(self.frame_right, text="Capture (Register)", command=self.capture_for_register)
        self.btn_capture.pack(pady=6)

        self.btn_recognize_once = ctk.CTkButton(self.frame_right, text="Recognize Once", command=self.recognize_once)
        self.btn_recognize_once.pack(pady=6)

        self.info_text = ctk.CTkLabel(self.frame_right, text="Status: Idle", wraplength=260, justify="left")
        self.info_text.pack(pady=10)

        # internal state
        self.last_frame = None              # raw BGR frame most recent
        self.display_image = None           # PhotoImage reference
        self.last_analysis = None           # dict returned by analyze_frame
        self.last_match_name = None         # name from match_face (string or None)
        self.show_overlay = True            # tampilkan overlay di preview

        # ensure data dirs and encodings
        build_encodings()

        # camera thread
        self.cam_thread = CameraThread(self.on_frame)
        self.cam_thread.start()

        # proper close
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # frame callback (dari CameraThread) -> update GUI display (dengan overlay)
    def on_frame(self, frame_bgr):
        # simpan raw
        self.last_frame = frame_bgr

        # Salin frame agar tidak mengubah aslinya
        disp = frame_bgr.copy()

        # Jika ada hasil match/analysis terbaru, gambar overlay teks
        try:
            # draw name if exists
            if self.last_match_name:
                label = f"{self.last_match_name}"
                cv2.putText(disp, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 230, 50), 2, cv2.LINE_AA)

            # draw age/gender/emotion from last_analysis
            if self.last_analysis:
                age = self.last_analysis.get("age")
                gender = self.last_analysis.get("gender")
                emotion = self.last_analysis.get("emotion")
                y = 60
                if age is not None:
                    cv2.putText(disp, f"Age: {age}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
                    y += 30
                if gender:
                    cv2.putText(disp, f"Gender: {gender}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
                    y += 30
                if emotion:
                    cv2.putText(disp, f"Emotion: {emotion}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

        except Exception as e:
            # jangan biarkan overlay crash aplikasi
            print("Overlay error:", e)

        # konversi BGR -> RGB -> PIL -> PhotoImage
        try:
            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb).resize((640, 480))
            imgtk = ImageTk.PhotoImage(image=pil)
            # update GUI di main thread
            def updater():
                self.cam_label.configure(image=imgtk)
                self.cam_label.image = imgtk  # simpan referensi
            self.after(1, updater)
        except Exception as e:
            print("Render frame error:", e)

    # register / capture
    def capture_for_register(self):
        name = self.name_entry.get().strip()
        if not name:
            self.info_text.configure(text="❗ Masukkan nama sebelum capture!")
            return
        if self.last_frame is None:
            self.info_text.configure(text="❗ Tidak ada frame dari kamera.")
            return

        os.makedirs("data/known_faces", exist_ok=True)
        timestamp = int(time.time())
        tmp_path = f"data/known_faces/{name}_{timestamp}.jpg"
        cv2.imwrite(tmp_path, self.last_frame)

        uid = add_user(name, {"note": "registered via GUI"})
        add_user_images(name, [tmp_path])

        self.info_text.configure(text=f"📦 Membangun encoding untuk {name}...")
        build_encodings(force=True)

        self.info_text.configure(text=f"✅ User '{name}' berhasil ditambahkan.")

    # once recognition (menghasilkan match + analisis), lalu tampilkan di overlay
    def recognize_once(self):
        if self.last_frame is None:
            self.info_text.configure(text="⚠️ Tidak ada frame.")
            return

        # buat encoding dari frame (face_recognition atau deepface)
        enc = encode_image(self.last_frame)
        if enc is None:
            self.info_text.configure(text="😶 Wajah tidak terdeteksi. Coba lebih dekat / pencahayaan lebih baik.")
            self.last_match_name = None
            self.last_analysis = None
            return

        # cari kecocokan
        name = match_face(enc)
        self.last_match_name = name

        # jalankan analisis umur/gender/emotion
        try:
            analysis = analyze_frame(self.last_frame)
            self.last_analysis = analysis
        except Exception as e:
            print("analyze_frame error:", e)
            self.last_analysis = None

        # update info_text (panel kanan)
        age = self.last_analysis.get("age") if self.last_analysis else None
        gender = self.last_analysis.get("gender") if self.last_analysis else None
        emotion = self.last_analysis.get("emotion") if self.last_analysis else None

        if name:
            u = get_user_by_name(name)
            meta = u[2] if u else "{}"
            self.info_text.configure(text=(
                f"👤 Dikenali sebagai: {name}\n"
                f"🧠 Usia: {age}\n"
                f"🚻 Gender: {gender}\n"
                f"😊 Emosi: {emotion}"
            ))
        else:
            self.info_text.configure(text=(
                f"❓ Wajah tidak dikenal\n"
                f"🧠 Usia: {age}\n"
                f"🚻 Gender: {gender}\n"
                f"😊 Emosi: {emotion}"
            ))

    def on_close(self):
        # stop thread & tutup
        try:
            self.cam_thread.stop()
            time.sleep(0.05)
        except Exception:
            pass
        self.destroy()


# === ENTRY ===
if __name__ == "__main__":
    print("🚀 Memulai Advanced Face Recognition App...")
    build_encodings()  # pastikan encodings ada
    app = App()
    app.mainloop()
