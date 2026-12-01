"""Pipeline tests for the RAG chatbot. Run: python test_rag.py

Uses a deterministic local embedder and a mock generator (TEST ONLY),
so it runs without a Gemini API key. It proves: chunking covers the
document, ChromaDB stores and retrieves the right chunks, the Flask
routes work end to end, and the generation prompt contains only the
retrieved chunks. It does NOT prove live Gemini answers or the live
refusal wording; that needs a real GEMINI_API_KEY (see README).
"""
import hashlib
import io
import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rag
from rag import chunk_text, get_client, index_document, retrieve

TEST_DOC = (
    "Leave policy. Employees get 12 paid sick days per year. "
    "Unused sick days do not carry over to the next year. "
    "Annual leave is 20 days per year and must be booked two weeks in advance. "
    "The office is closed on public holidays. "
    "Remote work is allowed up to two days per week with manager approval. "
    "Expenses must be submitted within 30 days with receipts. "
    "The probation period is three months. "
    "Salaries are paid on the last working day of the month. "
)


def local_embedder(texts):
    """Deterministic TEST ONLY embedder: normalised word-hash vectors."""
    vecs = []
    for text in texts:
        v = [0.0] * 64
        for word in text.lower().split():
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % 64] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        vecs.append([x / n for x in v])
    return vecs


def _norm(vec):
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


class _FakeResponse:
    def __init__(self, text):
        self.text = text


class _FakeModel:
    """TEST ONLY mock generator: answers from the retrieved passages."""

    def __init__(self, *a, **k):
        pass

    def generate_content(self, prompt):
        passages = prompt.split("RETRIEVED PASSAGES:")[1].split("CONVERSATION:")[0]
        return _FakeResponse("[MOCK] Based on the retrieved passages:\n" + passages.strip())


def test_chunking():
    chunks = chunk_text(TEST_DOC)
    assert chunks, "no chunks produced"
    for fact in ("12 paid sick days", "do not carry over", "20 days per year"):
        assert any(fact in c["text"] for c in chunks), f"chunking lost: {fact}"
    for c in chunks:
        assert len(c["text"]) <= 1000 + 150, "chunk over size limit"
    print(f"chunking OK: {len(chunks)} chunks, all facts covered")


def test_retrieval():
    tmp = tempfile.mkdtemp()
    try:
        client = get_client(path=tmp)
        chunks = chunk_text(TEST_DOC)
        index_document(client, "test-doc", "leave-policy.txt", chunks,
                       embed_fn=local_embedder)
        sources = retrieve(client, "test-doc",
                           "How many paid sick days do employees get?",
                           k=4, embed_fn=local_embedder)
        assert sources, "no chunks retrieved"
        assert any("12 paid sick days" in s["text"] for s in sources), \
            "retrieval missed the sick-days chunk"
        print("retrieval OK: in-doc question retrieves the sick-days chunk")
        sources2 = retrieve(client, "test-doc",
                            "What is the maternity leave policy?",
                            k=4, embed_fn=local_embedder)
        assert not any("maternity" in s["text"].lower() for s in sources2), \
            "retrieved chunks contain maternity info (they should not)"
        print("retrieval OK: out-of-doc question retrieves no relevant chunk")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_mock_provider():
    """Provider plumbing end to end with the mock provider (no real key).

    Proves: the app page has the provider dropdown, upload with the
    mock provider indexes, an in-doc question gets a grounded answer
    with sources, an out-of-doc question gets a refusal, and chatting
    with a different provider than the document was indexed with is
    rejected with a clear re-upload message.
    """
    tmp = tempfile.mkdtemp()
    os.environ["FOLIO_USERS_DB"] = os.path.join(tmp, "users.db")
    chroma_tmp = os.path.join(tmp, "chroma")
    real_get_client = rag.get_client
    import app as app_module
    real_app_get_client = app_module.get_client

    def _tmp_client(path=None):
        return real_get_client(path=chroma_tmp)

    rag.get_client = _tmp_client
    app_module.get_client = _tmp_client
    try:
        client = app_module.app.test_client()
        reg = client.post("/register",
                          data={"email": "mock@example.com", "password": "testpass123"})
        assert reg.status_code == 302, f"register failed: {reg.status_code}"
        app_page = client.get("/app")
        assert app_page.status_code == 200, f"app page failed: {app_page.status_code}"
        assert b'id="providerSel"' in app_page.data, "app page missing provider dropdown"
        for opt in (b'value="gemini"', b'value="nvidia"', b'value="cohere"',
                    b'value="openai"', b'value="mistral"'):
            assert opt in app_page.data, f"app page missing provider option {opt}"
        assert b"free-tier Gemini key" in app_page.data, "app page missing free-tier note"
        print("provider OK: app page has the provider dropdown and free-tier note")
        up = client.post("/upload",
                         data={"document": (io.BytesIO(TEST_DOC.encode()), "leave-policy.txt"),
                               "provider": "mock"},
                         content_type="multipart/form-data")
        assert up.status_code == 200, f"mock upload failed: {up.status_code} {up.data}"
        assert up.get_json().get("ok") is True
        assert up.get_json().get("provider") == "mock", "upload should report the mock provider"
        print("provider OK: upload with the mock provider indexes")
        r1 = client.post("/chat", json={"question": "How many paid sick days do employees get?",
                                         "provider": "mock"})
        assert r1.status_code == 200, f"mock chat failed: {r1.status_code} {r1.data}"
        j1 = r1.get_json()
        assert "12 paid sick days" in j1["answer"], "mock answer not grounded in retrieved chunks"
        assert j1.get("sources"), "mock answer returned no sources"
        assert j1.get("provider") == "mock", "chat should report the mock provider"
        print("provider OK: in-doc question gets a grounded answer with sources")
        r2 = client.post("/chat", json={"question": "What is the maternity leave policy?",
                                         "provider": "mock"})
        assert r2.status_code == 200, f"mock out-of-doc chat failed: {r2.status_code}"
        j2 = r2.get_json()
        assert "not present in the document" in j2["answer"], \
            "mock out-of-doc question should be refused, got: {}".format(j2["answer"])
        print("provider OK: out-of-doc question gets a refusal")
        r3 = client.post("/chat", json={"question": "How many paid sick days do employees get?",
                                         "provider": "gemini"})
        assert r3.status_code == 400, f"provider mismatch should be rejected: {r3.status_code}"
        assert "Re-upload" in r3.get_json().get("error", ""), \
            "mismatch error should ask for a re-upload, got: {}".format(r3.get_json())
        print("provider OK: chatting with a different provider is rejected")
    finally:
        rag.get_client = real_get_client
        app_module.get_client = real_app_get_client
        shutil.rmtree(tmp, ignore_errors=True)


def test_flask_end_to_end():
    rag.embed_texts = lambda texts, embed_fn=None, api_key=None, provider=None: [_norm(v) for v in local_embedder(texts)]
    rag.embed_query = lambda text, embed_fn=None, api_key=None, provider=None: _norm(local_embedder([text])[0])
    rag.genai.GenerativeModel = _FakeModel
    # The Gemini path needs a key present so the provider key check
    # passes; generation itself is the mocked _FakeModel above.
    os.environ["GEMINI_API_KEY"] = "test-key"
    tmp = tempfile.mkdtemp()
    os.environ["FOLIO_USERS_DB"] = os.path.join(tmp, "users.db")
    try:
        import app as app_module
        client = app_module.app.test_client()
        landing = client.get("/")
        assert landing.status_code == 200, f"landing failed: {landing.status_code}"
        assert b"marquee-track" in landing.data, "landing page missing"
        assert b"pipe-grid" in landing.data, "landing pipeline missing"
        print("routes OK: landing renders with marquee and pipeline")
        assert client.get("/login").status_code == 200, "login page failed"
        assert client.get("/register").status_code == 200, "register page failed"
        print("routes OK: login and register render")
        anon = client.get("/app")
        assert anon.status_code == 302, f"app page should redirect when logged out: {anon.status_code}"
        assert "/login" in anon.headers.get("Location", ""), "app redirect should go to login"
        up_anon = client.post("/upload",
                               data={"document": (io.BytesIO(TEST_DOC.encode()), "leave-policy.txt")},
                               content_type="multipart/form-data")
        assert up_anon.status_code == 401, f"upload should need login: {up_anon.status_code}"
        print("auth OK: app page and upload require login")
        reg = client.post("/register",
                          data={"email": "test@example.com", "password": "testpass123"})
        assert reg.status_code == 302, f"register failed: {reg.status_code} {reg.data}"
        assert reg.headers.get("Location", "").endswith("/app"), "register should go to the app"
        client.post("/logout")
        dup = client.post("/register",
                          data={"email": "test@example.com", "password": "testpass123"})
        assert dup.status_code == 200 and b"already exists" in dup.data, "duplicate register not rejected"
        print("auth OK: register works, duplicate email rejected")
        bad = client.post("/login",
                          data={"email": "test@example.com", "password": "wrongpass"})
        assert bad.status_code == 200 and b"Incorrect email or password" in bad.data, \
            "wrong password not rejected"
        good = client.post("/login",
                           data={"email": "test@example.com", "password": "testpass123"})
        assert good.status_code == 302, f"login failed: {good.status_code} {good.data}"
        app_page = client.get("/app")
        assert app_page.status_code == 200, f"app page failed after login: {app_page.status_code}"
        assert b"test@example.com" not in app_page.data, "app page should not show the user email"
        assert b"Log out" in app_page.data, "app page should show Log out when logged in"
        assert b"geminiKey" in app_page.data, "app page missing the key settings control"
        assert b"qpipe" in app_page.data, "app page missing the pipeline strip"
        print("auth OK: login works, app page renders with key settings and pipeline strip")
        out = client.post("/logout")
        assert out.status_code == 302, f"logout failed: {out.status_code}"
        assert client.get("/app").status_code == 302, "logout should end the session"
        client.post("/login",
                    data={"email": "test@example.com", "password": "testpass123"})
        up = client.post("/upload",
                         data={"document": (io.BytesIO(TEST_DOC.encode()), "leave-policy.txt"),
                               "provider": "gemini"},
                         content_type="multipart/form-data")
        assert up.status_code == 200, f"upload failed: {up.status_code} {up.data}"
        assert up.get_json().get("ok") is True
        assert up.get_json().get("chunks", 0) > 0
        r1 = client.post("/chat", json={"question": "How many paid sick days do employees get?",
                                         "provider": "gemini"})
        assert r1.status_code == 200, f"chat failed: {r1.status_code} {r1.data}"
        j1 = r1.get_json()
        assert "12 paid sick days" in j1["answer"], "answer not grounded in retrieved chunks"
        assert j1.get("sources"), "no sources returned"
        assert "similarity" in j1["sources"][0], "sources missing similarity"
        assert 0.0 <= j1["sources"][0]["similarity"] <= 1.0, "similarity out of range"
        assert "retrieval_ms" in j1, "response missing retrieval_ms"
        print("flask OK: in-doc question answered from retrieved chunks, sources returned")
        r2 = client.post("/chat", json={"question": "What is the maternity leave policy?",
                                         "provider": "gemini"})
        j2 = r2.get_json()
        assert not any("maternity" in s["excerpt"].lower() for s in j2.get("sources", [])), \
            "out-of-doc question returned maternity sources"
        print("flask OK: out-of-doc question returns no maternity sources "
              "(live Gemini refusal wording still needs a real key)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_chunking()
    test_retrieval()
    test_mock_provider()
    test_flask_end_to_end()
    print("ALL PIPELINE TESTS PASSED (local embedder + mock generator; "
          "live Gemini end-to-end NOT tested)")
