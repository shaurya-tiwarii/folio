import os
import time
from functools import wraps

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from pypdf import PdfReader
from docx import Document
import google.generativeai as genai

from auth import check_password, create_user, find_user
from rag import (
    TOP_K,
    answer,
    chunk_text,
    delete_document,
    get_client,
    index_document,
    public_sources,
    retrieve,
)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "folio-dev")
genai.configure(api_key=os.getenv("GEMINI_API_KEY", ""))
MAX_CHARS = 200000
DOCS = {}  # token -> {"filename": ..., "chunks": n}


def extract(file):
    name = file.filename.lower()
    if name.endswith(".txt"):
        return file.read().decode("utf-8", "ignore")
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError("Supported files: TXT, PDF, DOCX")


def _safe_next(value):
    """Return a safe relative redirect target, or /app."""
    if value and value.startswith("/") and not value.startswith("//"):
        return value
    return "/app"


def _client_key(form=None, payload=None):
    """A per-request Gemini key from the browser, or None.

    The key is a local variable only. It is never stored in the
    session, the database, or anywhere on the server.
    """
    raw = ""
    if form is not None:
        raw = form.get("gemini_key", "") or ""
    elif payload is not None:
        raw = payload.get("gemini_key", "") or ""
    return raw.strip() or None


def _friendly_error(e):
    """Return a user-readable error message.

    The Gemini library's missing-key error names GOOGLE_API_KEY, but
    this app reads GEMINI_API_KEY, so that raw message sends the user
    to the wrong variable. Reword it to point at the key card.
    """
    msg = str(e)
    if "No API_KEY or ADC found" in msg:
        return ("No Gemini API key is set. Add your key in the "
                "'Your Gemini key (optional)' card on this page, "
                "or set GEMINI_API_KEY on the server.")
    return msg


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def api_login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return jsonify(error="Login required."), 401
        return view(*args, **kwargs)

    return wrapped


@app.route("/")
def index():
    return render_template("landing.html")


@app.route("/app")
@login_required
def app_page():
    return render_template("index.html", user_email=session.get("user_email"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect("/app")
    error = None
    if request.method == "POST":
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        user, error = create_user(email, password)
        if user is not None:
            session["user_id"] = user["id"]
            session["user_email"] = user["email"]
            return redirect(_safe_next(request.args.get("next")))
    return render_template("register.html", error=error)


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect("/app")
    error = None
    if request.method == "POST":
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        user = find_user(email)
        if user is not None and check_password(user, password):
            session["user_id"] = user["id"]
            session["user_email"] = user["email"]
            return redirect(_safe_next(request.args.get("next")))
        error = "Incorrect email or password."
    return render_template("login.html", error=error)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect("/")


@app.post("/upload")
@api_login_required
def upload():
    try:
        f = request.files["document"]
        filename = f.filename
        text = extract(f)[:MAX_CHARS]
        chunks = chunk_text(text)
        if not chunks:
            return jsonify(ok=False, error="No readable text found in the document."), 400
        client = get_client()
        old_token = session.get("doc_token")
        if old_token:
            delete_document(client, old_token)
            DOCS.pop(old_token, None)
        token = os.urandom(16).hex()
        n = index_document(client, token, filename, chunks,
                           api_key=_client_key(form=request.form))
        DOCS[token] = {"filename": filename, "chunks": n}
        session["doc_token"] = token
        session["history"] = []
        return jsonify(ok=True, preview=text[:1000], chunks=n)
    except Exception as e:
        return jsonify(ok=False, error=_friendly_error(e)), 400


@app.post("/chat")
@api_login_required
def chat():
    meta = DOCS.get(session.get("doc_token", ""))
    if not meta:
        return jsonify(error="Upload a document first."), 400
    q = (request.json or {}).get("question", "").strip()
    if not q:
        return jsonify(error="Ask a question."), 400
    client = get_client()
    started = time.perf_counter()
    key = _client_key(payload=request.json or {})
    try:
        sources = retrieve(client, session["doc_token"], q, k=TOP_K, api_key=key)
        retrieval_ms = round((time.perf_counter() - started) * 1000)
        history = session.get("history", [])
        text = answer(q, sources, history, api_key=key)
    except Exception as e:
        return jsonify(error=_friendly_error(e)), 400
    history += [{"role": "user", "text": q}, {"role": "assistant", "text": text}]
    session["history"] = history[-10:]
    return jsonify(answer=text, sources=public_sources(sources), retrieval_ms=retrieval_ms)


if __name__ == "__main__":
    app.run(debug=True)
