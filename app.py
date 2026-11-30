import os
import time

from flask import Flask, jsonify, render_template, request, session
from pypdf import PdfReader
from docx import Document
import google.generativeai as genai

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


@app.route("/")
def index():
    return render_template("landing.html")


@app.route("/app")
def app_page():
    return render_template("index.html")


@app.post("/upload")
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
        n = index_document(client, token, filename, chunks)
        DOCS[token] = {"filename": filename, "chunks": n}
        session["doc_token"] = token
        session["history"] = []
        return jsonify(ok=True, preview=text[:1000], chunks=n)
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 400


@app.post("/chat")
def chat():
    meta = DOCS.get(session.get("doc_token", ""))
    if not meta:
        return jsonify(error="Upload a document first."), 400
    q = request.json.get("question", "").strip()
    if not q:
        return jsonify(error="Ask a question."), 400
    client = get_client()
    started = time.perf_counter()
    sources = retrieve(client, session["doc_token"], q, k=TOP_K)
    retrieval_ms = round((time.perf_counter() - started) * 1000)
    history = session.get("history", [])
    text = answer(q, sources, history)
    history += [{"role": "user", "text": q}, {"role": "assistant", "text": text}]
    session["history"] = history[-10:]
    return jsonify(answer=text, sources=public_sources(sources), retrieval_ms=retrieval_ms)


if __name__ == "__main__":
    app.run(debug=True)
