# database.py
import os
import sqlite3
import json
from datetime import datetime

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "users.db")

def init_db():
    """Inisialisasi database dan tabel pengguna"""
    os.makedirs(DATA_DIR, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            metadata TEXT,
            created_at TEXT
        )
        """)
        conn.commit()

def add_user(name: str, metadata: dict):
    """Menambahkan user baru ke database"""
    init_db()  # pastikan DB ada
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO users (name, metadata, created_at)
                VALUES (?, ?, ?)
            """, (name, json.dumps(metadata), datetime.utcnow().isoformat()))
            conn.commit()
            return cur.lastrowid
    except sqlite3.IntegrityError:
        # jika nama sudah ada, abaikan duplikat
        return None

def get_user_by_name(name: str):
    """Mengambil data user berdasarkan nama"""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, name, metadata, created_at FROM users WHERE name=?", (name,))
        return cur.fetchone()

def get_user_by_id(uid: int):
    """Mengambil data user berdasarkan ID"""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, name, metadata, created_at FROM users WHERE id=?", (uid,))
        return cur.fetchone()

def list_users():
    """Menampilkan daftar semua user"""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, name FROM users ORDER BY id DESC")
        return cur.fetchall()

# Buat DB otomatis saat modul diimport
init_db()
