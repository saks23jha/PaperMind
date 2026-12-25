# Autonomous arXiv Paper Digest & QA Agent

An AI research assistant that fetches a paper from arXiv, extracts and indexes its text in FAISS, generates a structured executive briefing with Gemini, and answers grounded follow-up questions.

## Features

- Accepts a research topic, arXiv ID (e.g. `2306.04338`), or arXiv URL
- Downloads, parses (PyMuPDF), and chunks (1200 words, 200 overlap) the PDF
- Embeds chunks with Gemini (`gemini-embedding-001`) and stores them in FAISS
- Generates a structured JSON briefing with Gemini
- Answers follow-up questions grounded strictly in retrieved paper chunks
- Available as a **CLI** (`app/main.py`) and a **FastAPI backend** (`app/api.py`) + single-file web UI (`Frontend/index.html`)

## Project Structure

```text
arxiv-paper-agent/
├── app/
│   ├── __init__.py
│   ├── arxiv.py         # Query parsing, arXiv API, PDF download/parse, chunking
│   ├── vector_store.py  # Lightweight FAISS vector index
│   ├── llm.py           # Shared Gemini client (retry, briefing, QA, embeddings)
│   ├── graph.py         # AgentState and LangGraph workflow
│   ├── api.py           # FastAPI endpoints (/, /health, /analyze, /ask)
│   └── main.py          # CLI entry point
├── Frontend/
│   └── index.html       # PaperMind web interface
├── requirements.txt
└── .env                 # GEMINI_API_KEY (not committed)
```

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

## Usage

### CLI

```powershell
python -m app.main
```

Enter a research topic, arXiv ID (e.g. `2306.04338`), or arXiv URL, review the briefing, then ask follow-up questions. Type `exit` to quit.

### Web API + Frontend

Start the FastAPI server:

```powershell
uvicorn app.api:app --reload
```

Then open `http://127.0.0.1:8000` in your browser (or whichever port you chose).

### Endpoints

- `GET /` — PaperMind web UI (`Frontend/index.html`)
- `GET /health` — Health check
- `POST /analyze` — `{ "query": "2306.04338" }` → `{ "session_id", "briefing" }`
- `POST /ask` — `{ "session_id", "question" }` → `{ "session_id", "question", "answer" }`

### Deploy Free on Render

1. Push this repo to GitHub.
2. On [render.com](https://render.com), click **New → Blueprint** (uses [render.yaml](render.yaml)) or **New → Web Service** (Python runtime).
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app.api:app --host 0.0.0.0 --port $PORT`
3. Set the `GEMINI_API_KEY` environment variable and deploy.

## Tech Stack

Python · LangGraph · arXiv API · PyMuPDF · FAISS · Google Gemini · FastAPI
