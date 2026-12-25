
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.graph import build_graph, qa_node


# --------------------------------------------------
# Application Setup
# --------------------------------------------------

app = FastAPI(
    title="arXiv Paper Digest & QA Agent",
    description="AI-powered research paper analysis and Q&A",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this when frontend is deployed
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build the LangGraph workflow once
graph = build_graph()

# Temporary in-memory session storage
sessions: dict[str, dict] = {}


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class AnalyzeRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class QuestionRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=2000)


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "arXiv Paper Digest & QA Agent API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


# --------------------------------------------------
# Analyze Research Paper
# --------------------------------------------------

@app.post("/analyze")
def analyze_paper(request: AnalyzeRequest):

    user_query = request.query.strip()

    if not user_query:
        raise HTTPException(
            status_code=400,
            detail="Please enter a research topic or arXiv ID."
        )

    initial_state = {
        "user_query": user_query,
        "conversation_history": [],
    }

    try:
        state = graph.invoke(initial_state)

        if state.get("error"):
            raise HTTPException(
                status_code=500,
                detail=state["error"]
            )

        briefing = state.get("briefing")

        if not briefing:
            raise HTTPException(
                status_code=500,
                detail="The agent could not generate a paper briefing."
            )

        session_id = str(uuid4())

        # Keep the complete agent state for follow-up questions
        sessions[session_id] = state

        return {
            "session_id": session_id,
            "briefing": briefing,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Paper analysis failed: {str(exc)}"
        ) from exc


# --------------------------------------------------
# Follow-up Question Answering
# --------------------------------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    session_id = request.session_id
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please analyze the paper again."
        )

    try:
        state = sessions[session_id]

        qa_state = {
            **state,
            "question": question,
        }

        updated_state = qa_node(qa_state)

        if updated_state.get("error"):
            raise HTTPException(
                status_code=500,
                detail=updated_state["error"]
            )

        # Save updated conversation history
        sessions[session_id] = updated_state

        return {
            "session_id": session_id,
            "question": question,
            "answer": updated_state.get("answer"),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {str(exc)}"
        ) from exc
