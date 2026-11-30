# AI DMS Chatbot

A small document Q&A chatbot with real RAG. Upload a PDF, DOCX or TXT file and ask questions about it.

## How it works
1. The document text is split into overlapping chunks (1000 chars, 150 overlap).
2. Each chunk is embedded with Gemini text-embedding-004 and stored in a local ChromaDB vector store.
3. Your question is embedded the same way and the top 4 most similar chunks are retrieved.
4. Gemini 2.5 Flash answers using ONLY those retrieved chunks, with citations to the source chunks. If the chunks do not contain the answer, it says the information is not present in the document.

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
Open http://127.0.0.1:5000, upload a document, and start asking.

Get a free API key from Google AI Studio (aistudio.google.com).

## Tests
```bash
python test_rag.py
```
Runs the pipeline tests with a local test embedder and a mock generator (no key needed). A live end-to-end test with Gemini needs `GEMINI_API_KEY` set.

## Tech
Python, Flask, google-generativeai, pypdf, python-docx, ChromaDB
