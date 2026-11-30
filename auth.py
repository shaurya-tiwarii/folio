"""User accounts for Folio, stored in SQLite with hashed passwords.

The users file is local to the app. On Render free tier the filesystem
is ephemeral, so accounts reset on redeploy. Nothing here stores a
Gemini API key; keys live in the browser or in server env vars only.
"""
import os
import sqlite3

from werkzeug.security import check_password_hash, generate_password_hash


def db_path():
    return os.getenv("FOLIO_USERS_DB", "users.db")


def init_db(path=None):
    path = path or db_path()
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "email TEXT UNIQUE NOT NULL, "
            "password_hash TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT (datetime('now'))"
            ")"
        )
        conn.commit()


def create_user(email, password, path=None):
    """Create a user. Returns (user dict, None) or (None, error string)."""
    email = (email or "").strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        return None, "Enter a valid email address."
    if not password or len(password) < 8:
        return None, "Password must be at least 8 characters."
    init_db(path)
    try:
        with sqlite3.connect(path or db_path()) as conn:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                (email, generate_password_hash(password)),
            )
            conn.commit()
            return {"id": cur.lastrowid, "email": email}, None
    except sqlite3.IntegrityError:
        return None, "An account with that email already exists."


def find_user(email, path=None):
    """Return the user row dict for an email, or None."""
    email = (email or "").strip().lower()
    init_db(path)
    with sqlite3.connect(path or db_path()) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id, email, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    if row is None:
        return None
    return {"id": row["id"], "email": row["email"], "password_hash": row["password_hash"]}


def check_password(user, password):
    if user is None:
        return False
    return check_password_hash(user["password_hash"], password or "")
