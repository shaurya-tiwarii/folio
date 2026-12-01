# Folio

A general document chatbot with real RAG. Upload a PDF, DOCX or TXT file and ask questions about it. Every answer comes only from the document, with the source chunks shown under it.

## How it works
1. The document text is split into sentence-aware chunks (1000 chars, 150 overlap).
2. Each chunk is embedded with the chosen provider and stored in a local ChromaDB vector store.
3. Your question is embedded the same way and the top 4 most similar chunks are retrieved.
4. The provider answers using ONLY those retrieved chunks, citing the source chunk for each fact. If the chunks do not contain the answer, it says the information is not present in the document.

## Providers
Folio is not Gemini only. Five providers work for both indexing and answering:

| Provider | Embeddings model | Chat model | Server key |
| --- | --- | --- | --- |
| Gemini | models/gemini-embedding-001 | gemini-3.5-flash-lite | GEMINI_API_KEY |
| NVIDIA | nvidia/nv-embedqa-mistral-7b-v2 | meta/llama-3.1-8b-instruct | NVIDIA_API_KEY |
| Cohere | embed-english-v3.0 | command-r-08-2024 | COHERE_API_KEY |
| OpenAI | text-embedding-3-small | gpt-4o-mini | OPENAI_API_KEY |
| Mistral | mistral-embed | mistral-small-latest | MISTRAL_API_KEY |

NVIDIA, OpenAI and Mistral are called over their OpenAI-compatible HTTP APIs with plain httpx. Cohere is called over its v2 REST API. Gemini keeps the google-generativeai SDK path.

Two model IDs differ from the first plan, both checked in Dec 2026. NVIDIA nv-embed-v1 is retired, so the current free RAG equivalent nv-embedqa-mistral-7b-v2 is used. The bare Cohere "command-r" alias is deprecated, so the dated command-r-08-2024 ID is used.

A document is indexed with the provider chosen in the BYOK card, and answers for that document always use the same provider. Vectors are tied to the embedding model and its dimension, so switching providers needs a re-upload of the document. The app refuses a chat request that names a different provider than the one the document was indexed with.

Server key precedence: the server default provider is Gemini when GEMINI_API_KEY is set. If Gemini is absent, the first of NVIDIA, Cohere, OpenAI, Mistral that has a server key set becomes the default, in that order. If no key is set at all, the default stays Gemini and the app reports the missing Gemini key. Set any of the server keys as environment variables on the host; a user key from the BYOK card always wins over the server key for that request.

## Why this RAG pipeline is better than a whole-document chatbot
The earlier version of this app sent the entire document to the model on every question. That works for short files and breaks past about 120,000 characters, and the answer has no link back to where it came from.

Retrieval changes three things. First, cost and size: each question sends only the four most relevant chunks, not the whole file, so a long document costs the same per question as a short one. Second, traceability: every fact in an answer is tied to a named chunk with a similarity score, so you can check it instead of trusting it. Third, freshness: a new document is indexed in place, no model change and no re-sending of old files.

The honest limit: retrieval can miss. If the answer needs facts from distant parts of one document, or several steps of reasoning across sections, the top 4 chunks may not contain all of it. Published comparisons of the two approaches found long-context prompting more accurate on synthesis-heavy questions, at about 26 times the per-query token cost (arXiv 2606.20898). This app picks the cheap, traceable side of that trade and says so when the evidence is missing, rather than guessing.

## How to run
```bash
pip install -r requirements.txt
```
Create a `.env` file with your key:
```
GEMINI_API_KEY=your_key_here
```
Then:
```bash
python app.py
```
Open http://127.0.0.1:5000. The landing page is public. Register an account, log in, then upload a document and start asking.

Get a free API key from Google AI Studio (aistudio.google.com).

## Accounts
Register and log in with an email and password. Accounts live in a local SQLite file (`users.db`) and passwords are hashed with Werkzeug. The chat page, upload and chat API all require login. Note: on Render free tier the filesystem is ephemeral, so `users.db` is wiped on redeploy and accounts reset. The same applies to the ChromaDB store: documents need re-uploading after a redeploy.

## Bring your own key
In the app, under "Your API key (optional)", pick a provider and add your own API key for it. The key and the provider are kept in your browser (localStorage) and sent with each upload and chat request. The server uses them only for that request and never stores them. Leave the key empty to use the server key. The document is indexed with the provider you choose, so switching providers needs a re-upload.

The server runs on a free-tier Gemini key, so it can run out. Add your own key to keep going.

## Tests
```bash
python test_rag.py
```
Runs the pipeline tests with a local test embedder and a mock generator (no key needed), plus a mock-provider test that proves the provider plumbing end to end: index with the mock provider, get a grounded answer with sources for an in-doc question, get a refusal for an out-of-doc question, and get a clear rejection when the chat names a different provider than the document was indexed with. A live end-to-end test with Gemini needs `GEMINI_API_KEY` set.

## Tech
Python, Flask, google-generativeai, httpx, pypdf, python-docx, ChromaDB

Models, verified live with the current key on 2026-11-30: embeddings use gemini-embedding-001 and generation uses gemini-3.5-flash-lite. The older text-embedding-004 and gemini-2.5-flash return 404 for new keys, and gemini-3.6-flash and gemini-3.8-flash returned 503 (high demand) at check time. If generation starts failing, check the live model list first and update GENERATE_MODEL in rag.py to a model that answers.

Note on the Gemini SDK: this app still uses `google-generativeai`, which Google has deprecated in favour of `google-genai`. It stays for now because the package works and the live code paths cannot be re-proven from this machine without a live end-to-end test. The switch to `google-genai` is planned after the first live deploy test.

## Limits and next steps
- One document at a time. Uploading a new document replaces the last one.
- Pure vector retrieval. The biggest known next wins, in order: hybrid search (vector plus keyword, so exact names and codes are found), a re-ranker over more candidates, query rewriting so follow-up questions carry their context into retrieval, multi-document indexing, and a calibrated similarity threshold so clearly irrelevant retrievals refuse fast instead of leaning on the model to refuse.
