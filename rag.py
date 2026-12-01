"""Real RAG helpers for Folio.

Pipeline: extract -> chunk -> embed (provider embeddings)
-> store in ChromaDB -> top-k retrieval -> generate with the provider
grounded in the retrieved chunks only.

Providers: Gemini, NVIDIA, Cohere, OpenAI and Mistral. Each provider
supplies both an embeddings model and a chat model, so a document is
indexed and answered with the same provider. Vectors are tied to the
embedding model and its dimension, so switching providers needs a
re-upload of the document.

Nothing here is a mock except the "mock" provider, which exists only
for tests: it returns deterministic word-hash embeddings and a canned
grounded answer, and never calls a network. It is not shown in the
app UI. The only other test-only pieces live in test_rag.py.
"""
import contextlib
import hashlib
import json
import math
import os
import re

import chromadb
import google.generativeai as genai
import httpx

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "folio_chunks"
SERVER_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Default Gemini models, kept from the original Gemini-only build.
GEMINI_EMBED_MODEL = "models/gemini-embedding-001"
GEMINI_GENERATE_MODEL = "gemini-3.5-flash-lite"

# Provider registry. "kind" selects the wire protocol:
#   gemini       - google-generativeai SDK (unchanged original path)
#   openai       - OpenAI-compatible /embeddings and /chat/completions
#   cohere       - Cohere v2 /embed and /chat
#   mock         - deterministic, no network, tests only
# Model IDs were checked against the providers docs in Dec 2026.
# NVIDIA embed: nv-embed-v1 is retired, so the current free RAG
# equivalent nv-embedqa-mistral-7b-v2 is used instead.
# Cohere chat: the bare "command-r" alias is deprecated, so the dated
# command-r-08-2024 ID is used instead.
PROVIDERS = {
    "gemini": {
        "label": "Gemini",
        "kind": "gemini",
        "env_key": "GEMINI_API_KEY",
        "embed_model": GEMINI_EMBED_MODEL,
        "generate_model": GEMINI_GENERATE_MODEL,
    },
    "nvidia": {
        "label": "NVIDIA",
        "kind": "openai",
        "env_key": "NVIDIA_API_KEY",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "embed_model": "nvidia/nv-embedqa-mistral-7b-v2",
        "generate_model": "meta/llama-3.1-8b-instruct",
    },
    "cohere": {
        "label": "Cohere",
        "kind": "cohere",
        "env_key": "COHERE_API_KEY",
        "base_url": "https://api.cohere.com/v2",
        "embed_model": "embed-english-v3.0",
        "generate_model": "command-r-08-2024",
    },
    "openai": {
        "label": "OpenAI",
        "kind": "openai",
        "env_key": "OPENAI_API_KEY",
        "base_url": "https://api.openai.com/v1",
        "embed_model": "text-embedding-3-small",
        "generate_model": "gpt-4o-mini",
    },
    "mistral": {
        "label": "Mistral",
        "kind": "openai",
        "env_key": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
        "embed_model": "mistral-embed",
        "generate_model": "mistral-small-latest",
    },
}

# Server default provider: Gemini when its key is set, otherwise the
# first other provider that has a server key, otherwise Gemini so the
# missing-key error still names the default.
def _default_provider():
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    for name in ("nvidia", "cohere", "openai", "mistral"):
        if os.getenv(PROVIDERS[name]["env_key"]):
            return name
    return "gemini"


DEFAULT_PROVIDER = _default_provider()


def resolve_provider(name):
    """Normalise a provider name to a registry key, or raise ValueError."""
    if not name:
        return DEFAULT_PROVIDER
    key = str(name).strip().lower()
    if key in PROVIDERS or key == "mock":
        return key
    raise ValueError(
        "Unknown provider: {!r}. Choose one of: {}.".format(
            name, ", ".join(PROVIDERS)
        )
    )


def server_key_for(provider):
    """The server env var key for a provider, or an empty string."""
    cfg = PROVIDERS.get(provider)
    if not cfg:
        return ""
    return os.getenv(cfg["env_key"], "")


def provider_label(provider):
    """The display label for a provider, including the test-only mock."""
    if provider == "mock":
        return "Mock"
    cfg = PROVIDERS.get(provider)
    return cfg["label"] if cfg else provider


def provider_key(provider, api_key=None):
    """The key to use for a provider: a per-request key wins, else the server key."""
    if api_key:
        return api_key
    return server_key_for(provider) or None


def _missing_key_message(provider):
    cfg = PROVIDERS.get(provider, {})
    label = cfg.get("label", provider)
    env_key = cfg.get("env_key", "")
    return (
        "No {} API key is set. Add your key in the "
        "'Your API key (optional)' card on this page, "
        "or set {} on the server.".format(label, env_key)
    )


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


def _http_post(url, api_key, payload, timeout=120):
    """POST JSON with a Bearer key and return the parsed JSON body."""
    try:
        resp = httpx.post(
            url,
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
    except httpx.HTTPError as e:
        raise ValueError("Provider request failed: {}".format(e))
    if resp.status_code >= 400:
        body = resp.text[:300]
        raise ValueError(
            "Provider request failed (HTTP {}): {}".format(resp.status_code, body)
        )
    return resp.json()


def _openai_embed(base_url, model, api_key, texts, input_type=None):
    """Embeddings via an OpenAI-compatible /embeddings endpoint."""
    payload = {"model": model, "input": texts}
    if input_type:
        payload["input_type"] = input_type
    data = _http_post(base_url.rstrip("/") + "/embeddings", api_key, payload)
    items = sorted(data.get("data", []), key=lambda d: d.get("index", 0))
    return [item["embedding"] for item in items]


def _openai_chat(base_url, model, api_key, prompt):
    """Chat via an OpenAI-compatible /chat/completions endpoint."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    data = _http_post(base_url.rstrip("/") + "/chat/completions", api_key, payload)
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Provider returned no answer.")
    return choices[0].get("message", {}).get("content", "")


def _cohere_embed(model, api_key, texts, input_type):
    """Embeddings via Cohere v2 /embed."""
    data = _http_post(
        "https://api.cohere.com/v2/embed",
        api_key,
        {
            "model": model,
            "texts": texts,
            "input_type": input_type,
            "embedding_types": ["float"],
        },
    )
    return data.get("embeddings", {}).get("float", [])


def _cohere_chat(model, api_key, prompt):
    """Chat via Cohere v2 /chat."""
    data = _http_post(
        "https://api.cohere.com/v2/chat",
        api_key,
        {"model": model, "messages": [{"role": "user", "content": prompt}]},
    )
    message = data.get("message", {})
    parts = []
    for block in message.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    if not parts:
        raise ValueError("Provider returned no answer.")
    return "".join(parts)


_MOCK_DIM = 64
_MOCK_STOPWORDS = {
    "what", "is", "the", "how", "many", "do", "does", "did", "are", "a",
    "an", "in", "of", "per", "year", "get", "gets", "i", "you", "he",
    "she", "it", "we", "they", "this", "that", "and", "or", "to", "for",
    "on", "by", "with", "from", "at", "as", "be", "been", "was", "were",
    "will", "would", "can", "could", "should", "please", "tell", "me",
    "about", "give", "show", "list", "when", "where", "why", "which",
    "who", "whom", "whose", "if", "then", "than", "so", "such", "no",
    "not", "only", "own", "same", "too", "very", "just", "also", "more",
    "most", "other", "some", "any", "all", "each", "every", "both",
    "few", "one", "two", "first", "last", "new", "old", "good", "bad",
    "big", "small", "long", "short", "high", "low", "right", "left",
    "up", "down", "out", "off", "over", "under", "again", "further",
    "once", "here", "there", "now",
}


def _mock_embed_texts(texts):
    """Deterministic TEST ONLY embedder: normalised word-hash vectors."""
    vecs = []
    for text in texts:
        v = [0.0] * _MOCK_DIM
        for word in text.lower().split():
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % _MOCK_DIM] += 1.0
        vecs.append(_normalize(v))
    return vecs


def _mock_generate(prompt):
    """Deterministic TEST ONLY generator.

    Returns the retrieved passages when the question is covered by
    them, otherwise refuses. Coverage means the question shares at
    least half its content words with the passages AND no long
    content word in the question is missing from the passages, so a
    question about a specific thing the document never mentions
    (for example maternity leave) is refused even when generic words
    like leave and policy do match. This proves the provider
    plumbing (grounded answer with sources, refusal when the answer
    is not in the document) without a real key.
    """
    try:
        passages = prompt.split("RETRIEVED PASSAGES:")[1].split("CONVERSATION:")[0]
        question = prompt.split("USER QUESTION:")[1]
    except IndexError:
        return "The information is not present in the document."
    qwords = {
        w for w in re.findall(r"[a-z0-9]+", question.lower())
        if w not in _MOCK_STOPWORDS
    }
    pwords = set(re.findall(r"[a-z0-9]+", passages.lower()))
    if not qwords:
        return "The information is not present in the document."
    overlap = len(qwords & pwords) / len(qwords)
    missing_specific = any(
        w not in pwords and len(w) >= 6 for w in qwords
    )
    if overlap >= 0.5 and not missing_specific:
        return "[MOCK] Based on the retrieved passages:\n" + passages.strip()
    return "The information is not present in the document."


def embed_texts(texts, embed_fn=None, api_key=None, provider=None):
    """Embed a list of texts with the chosen provider.

    embed_fn is a test-only override: a function taking a list of
    texts and returning a list of vectors. Production always uses
    the provider. api_key, when given, is used only for this call.
    provider names one of the PROVIDERS keys, or "mock" for tests.
    """
    if embed_fn is not None:
        return [_normalize(v) for v in embed_fn(texts)]
    provider = resolve_provider(provider)
    if provider == "mock":
        return _mock_embed_texts(texts)
    key = provider_key(provider, api_key)
    if not key:
        raise ValueError(_missing_key_message(provider))
    cfg = PROVIDERS[provider]
    if cfg["kind"] == "gemini":
        vectors = []
        with _api_key_scope(api_key):
            for i in range(0, len(texts), 100):
                batch = texts[i:i + 100]
                result = genai.embed_content(
                    model=cfg["embed_model"], content=batch,
                    task_type="retrieval_document",
                )
                vectors.extend(_normalize(v) for v in result["embedding"])
        return vectors
    if cfg["kind"] == "openai":
        # NVIDIA EmbedQA models need an input type: passage for indexing.
        input_type = "passage" if provider == "nvidia" else None
        return [
            _normalize(v)
            for v in _openai_embed(
                cfg["base_url"], cfg["embed_model"], key, texts,
                input_type=input_type,
            )
        ]
    if cfg["kind"] == "cohere":
        return [
            _normalize(v)
            for v in _cohere_embed(
                cfg["embed_model"], key, texts, "search_document"
            )
        ]
    raise ValueError("Unknown provider: {!r}.".format(provider))


def embed_query(text, embed_fn=None, api_key=None, provider=None):
    """Embed one query string. api_key, when given, is used only for this call."""
    if embed_fn is not None:
        return _normalize(embed_fn([text])[0])
    provider = resolve_provider(provider)
    if provider == "mock":
        return _mock_embed_texts([text])[0]
    key = provider_key(provider, api_key)
    if not key:
        raise ValueError(_missing_key_message(provider))
    cfg = PROVIDERS[provider]
    if cfg["kind"] == "gemini":
        with _api_key_scope(api_key):
            result = genai.embed_content(
                model=cfg["embed_model"], content=text,
                task_type="retrieval_query",
            )
        return _normalize(result["embedding"])
    if cfg["kind"] == "openai":
        input_type = "query" if provider == "nvidia" else None
        vecs = _openai_embed(
            cfg["base_url"], cfg["embed_model"], key, [text],
            input_type=input_type,
        )
        return _normalize(vecs[0])
    if cfg["kind"] == "cohere":
        vecs = _cohere_embed(cfg["embed_model"], key, [text], "search_query")
        return _normalize(vecs[0])
    raise ValueError("Unknown provider: {!r}.".format(provider))


def get_client(path=CHROMA_PATH):
    return chromadb.PersistentClient(path=path)


def index_document(client, doc_token, filename, chunks, embed_fn=None, api_key=None,
                   provider=None):
    """Embed chunks and store them in ChromaDB. Returns chunk count."""
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    texts = [c["text"] for c in chunks]
    ids = [f"{doc_token}:{i}" for i in range(len(chunks))]
    embeddings = embed_texts(texts, embed_fn=embed_fn, api_key=api_key,
                             provider=provider)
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


def retrieve(client, doc_token, query, k=TOP_K, embed_fn=None, api_key=None,
             provider=None):
    """Return the top-k chunks for a query, most similar first."""
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    qvec = embed_query(query, embed_fn=embed_fn, api_key=api_key, provider=provider)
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


def answer(question, sources, history, generate_fn=None, api_key=None, provider=None):
    """Generate an answer grounded ONLY in the retrieved chunks.

    generate_fn is a test-only override taking the prompt string and
    returning answer text. Production always uses the provider.
    api_key, when given, is used only for this call.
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
    provider = resolve_provider(provider)
    if provider == "mock":
        return _mock_generate(prompt)
    key = provider_key(provider, api_key)
    if not key:
        raise ValueError(_missing_key_message(provider))
    cfg = PROVIDERS[provider]
    if cfg["kind"] == "gemini":
        with _api_key_scope(api_key):
            model = genai.GenerativeModel(cfg["generate_model"])
            return model.generate_content(prompt).text
    if cfg["kind"] == "openai":
        return _openai_chat(cfg["base_url"], cfg["generate_model"], key, prompt)
    if cfg["kind"] == "cohere":
        return _cohere_chat(cfg["generate_model"], key, prompt)
    raise ValueError("Unknown provider: {!r}.".format(provider))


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
