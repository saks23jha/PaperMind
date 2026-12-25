from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.graph import build_graph, qa_node

FRONTEND_FILE = Path(__file__).resolve().parent.parent / "Frontend" / "index.html"

app = FastAPI(title="arXiv Paper Digest & QA Agent", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

graph = build_graph()
sessions: dict[str, dict] = {}


class AnalyzeRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class QuestionRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=2000)


@app.get("/")
def home():
    return FileResponse(FRONTEND_FILE)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze")
def analyze_paper(request: AnalyzeRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Please enter a research topic or arXiv ID.")

    state = graph.invoke({"user_query": query, "conversation_history": []})
    if state.get("error"):
        print(f"[/analyze error] {state['error']}")
        raise HTTPException(status_code=500, detail=state["error"])

    briefing = state.get("briefing")
    if not briefing:
        raise HTTPException(status_code=500, detail="The agent could not generate a paper briefing.")

    session_id = str(uuid4())
    sessions[session_id] = state
    return {"session_id": session_id, "briefing": briefing}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    state = sessions.get(request.session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found. Please analyze the paper again.")

    updated_state = qa_node({**state, "question": question})
    if updated_state.get("error"):
        print(f"[/ask error] {updated_state['error']}")
        raise HTTPException(status_code=500, detail=updated_state["error"])

    sessions[request.session_id] = updated_state
    return {
        "session_id": request.session_id,
        "question": question,
        "answer": updated_state.get("answer"),
    }
