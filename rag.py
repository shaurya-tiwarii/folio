"""Real RAG helpers for Folio.

Pipeline: extract -> chunk -> embed (Gemini text-embedding-004)
-> store in ChromaDB -> top-k retrieval -> generate with Gemini
grounded in the retrieved chunks only.

Nothing here is a mock: chunking, embeddings, the vector store and
retrieval are all real and run on every query. The only test-only
pieces live in test_rag.py, never in this module.
"""
import contextlib
import os
import re

import chromadb
import google.generativeai as genai

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
EMBED_MODEL = "models/gemini-embedding-001"
GENERATE_MODEL = "gemini-3.5-flash-lite"
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "folio_chunks"
SERVER_API_KEY = os.getenv("GEMINI_API_KEY", "")


@contextlib.contextmanager
def _api_key_scope(api_key):
    """Use a per-request Gemini key, never storing it.

    google-generativeai keeps one global client config, so a
    per-request key means reconfiguring it for the call and restoring
    the server key after. That is safe only when one request runs at
    a time in a worker process (gunicorn sync workers, the Render
    setup). The key is never written to disk, the session or the DB.
    """
    if not api_key:
        yield
        return
    genai.configure(api_key=api_key)
    try:
        yield
    finally:
        genai.configure(api_key=SERVER_API_KEY)


def _split_sentences(text):
    """Yield (sentence, start, end) for each sentence in text."""
    start = 0
    n = len(text)
    i = 0
    while i < n:
        if text[i] in ".!?" and (i + 1 >= n or text[i + 1].isspace()):
            end = i + 1
            sentence = text[start:end]
            if sentence.strip():
                yield sentence, start, end
            j = end
            while j < n and text[j].isspace():
                j += 1
            start = j
            i = j
        else:
            i += 1
    if start < n:
        tail = text[start:]
        if tail.strip():
            yield tail, start, n


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks.

    Returns a list of dicts: {"text", "start", "end"}. start/end are
    character offsets of the chunk's own sentences in `text`; the
    overlap tail is extra context copied from the previous chunk.
    Splits on sentence boundaries where possible; a single sentence
    longer than `size` is hard-split. Every sentence appears in at
    least one chunk.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    sentences = list(_split_sentences(text))
    units = []  # (unit_text, start, end)
    for sentence, s, e in sentences:
        while len(sentence) > size:
            units.append((sentence[:size], s, s + size))
            sentence = sentence[size - overlap:]
            s = s + size - overlap
        if sentence:
            units.append((sentence, s, e))
    if not units:
        return []
    chunks = []
    current = ""
    cur_start = None
    cur_end = None
    for unit, s, e in units:
        candidate = (current + " " + unit).strip() if current else unit
        if len(candidate) <= size:
            if cur_start is None:
                cur_start = s
            current = candidate
            cur_end = e
            continue
        chunks.append({"text": current, "start": cur_start, "end": cur_end})
        tail = current[-overlap:] if overlap else ""
        current = (tail + " " + unit).strip()
        cur_start = s
        cur_end = e
        if len(current) > size:
            current = unit
            cur_start = s
            cur_end = e
    if current:
        chunks.append({"text": current, "start": cur_start, "end": cur_end})
    return chunks


def _normalize(vec):
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec] if norm else vec


def embed_texts(texts, embed_fn=None, api_key=None):
    """Embed a list of texts with Gemini text-embedding-004.

    embed_fn is a test-only override: a function taking a list of
    texts and returning a list of vectors. Production always uses
    Gemini. api_key, when given, is used only for this call.
    """
    if embed_fn is not None:
        return [_normalize(v) for v in embed_fn(texts)]
    vectors = []
    with _api_key_scope(api_key):
        for i in range(0, len(texts), 100):
            batch = texts[i:i + 100]
            result = genai.embed_content(
                model=EMBED_MODEL, content=batch, task_type="retrieval_document"
            )
            vectors.extend(_normalize(v) for v in result["embedding"])
    return vectors


def embed_query(text, embed_fn=None, api_key=None):
    """Embed one query string. api_key, when given, is used only for this call."""
    if embed_fn is not None:
        return _normalize(embed_fn([text])[0])
    with _api_key_scope(api_key):
        result = genai.embed_content(
            model=EMBED_MODEL, content=text, task_type="retrieval_query"
        )
    return _normalize(result["embedding"])


def get_client(path=CHROMA_PATH):
    return chromadb.PersistentClient(path=path)


def index_document(client, doc_token, filename, chunks, embed_fn=None, api_key=None):
    """Embed chunks and store them in ChromaDB. Returns chunk count."""
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    texts = [c["text"] for c in chunks]
    ids = [f"{doc_token}:{i}" for i in range(len(chunks))]
    embeddings = embed_texts(texts, embed_fn=embed_fn, api_key=api_key)
    metadatas = [
        {
            "doc_token": doc_token,
            "filename": filename,
            "chunk_index": i,
            "char_start": c["start"],
            "char_end": c["end"],
        }
        for i, c in enumerate(chunks)
    ]
    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return len(chunks)


def delete_document(client, doc_token):
    """Remove all chunks belonging to one document token."""
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    collection.delete(where={"doc_token": doc_token})


def retrieve(client, doc_token, query, k=TOP_K, embed_fn=None, api_key=None):
    """Return the top-k chunks for a query, most similar first."""
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    qvec = embed_query(query, embed_fn=embed_fn, api_key=api_key)
    result = collection.query(
        query_embeddings=[qvec],
        n_results=k,
        where={"doc_token": doc_token},
        include=["documents", "metadatas", "distances"],
    )
    sources = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        sources.append(
            {
                "filename": meta["filename"],
                "chunk_index": meta["chunk_index"],
                "char_start": meta["char_start"],
                "char_end": meta["char_end"],
                "text": doc,
                "distance": dist,
            }
        )
    return sources


def answer(question, sources, history, generate_fn=None, api_key=None):
    """Generate an answer grounded ONLY in the retrieved chunks.

    generate_fn is a test-only override taking the prompt string and
    returning answer text. Production always uses Gemini. api_key,
    when given, is used only for this call.
    """
    context = "\n\n".join(
        f"[Source {i + 1}: {s['filename']}, chunk {s['chunk_index']}]\n{s['text']}"
        for i, s in enumerate(sources)
    )
    prompt = f"""You are a document question-answering assistant.
Answer ONLY using the retrieved passages below. Each passage is labelled
with its source. If the passages do not contain the answer, say that the
information is not present in the document. Do not invent facts.
Cite the source label (for example [Source 1]) for every fact you state.

RETRIEVED PASSAGES:
{context}

CONVERSATION:
{history}

USER QUESTION:
{question}
"""
    if generate_fn is not None:
        return generate_fn(prompt)
    with _api_key_scope(api_key):
        model = genai.GenerativeModel(GENERATE_MODEL)
        return model.generate_content(prompt).text


def public_sources(sources):
    """Sources safe to return to the browser: metadata plus excerpt."""
    out = []
    for s in sources:
        similarity = 1.0 - float(s.get("distance", 1.0))
        similarity = max(0.0, min(1.0, similarity))
        out.append(
            {
                "filename": s["filename"],
                "chunk_index": s["chunk_index"],
                "char_start": s["char_start"],
                "char_end": s["char_end"],
                "similarity": round(similarity, 3),
                "excerpt": s["text"][:300],
            }
        )
    return out
