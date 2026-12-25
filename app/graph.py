from typing import Optional, TypedDict

from langgraph.graph import END, StateGraph

from app.arxiv import chunk_text, download_pdf, fetch_paper, parse_pdf, understand_query
from app.llm import answer_question, embed_texts, generate_briefing
from app.vector_store import VectorStore


class AgentState(TypedDict, total=False):
    user_query: str
    query_type: str
    arxiv_id: Optional[str]
    selected_paper: dict
    pdf_path: Optional[str]
    paper_text: str
    chunks: list[str]
    vector_store_path: Optional[str]
    briefing: dict
    question: Optional[str]
    answer: Optional[str]
    conversation_history: list[dict]
    error: Optional[str]


def _step(state: AgentState, label: str, fn) -> AgentState:
    try:
        return {**state, **fn(state), "error": None}
    except Exception as exc:
        return {**state, "error": f"{label} failed: {exc}"}


def query_node(state: AgentState) -> AgentState:
    def run(s: AgentState) -> dict:
        query_type, arxiv_id = understand_query(s["user_query"])
        return {"query_type": query_type, "arxiv_id": arxiv_id}

    return _step(state, "Query understanding", run)


def retrieval_node(state: AgentState) -> AgentState:
    return _step(
        state,
        "Paper retrieval",
        lambda s: {"selected_paper": fetch_paper(s["query_type"], s["user_query"], s.get("arxiv_id"))},
    )


def download_node(state: AgentState) -> AgentState:
    return _step(
        state,
        "PDF download",
        lambda s: {"pdf_path": download_pdf(s["selected_paper"]["pdf_url"], s["selected_paper"]["arxiv_id"])},
    )


def parse_node(state: AgentState) -> AgentState:
    return _step(state, "PDF parsing", lambda s: {"paper_text": parse_pdf(s["pdf_path"])})


def chunk_node(state: AgentState) -> AgentState:
    return _step(state, "Text chunking", lambda s: {"chunks": chunk_text(s["paper_text"])})


def vector_node(state: AgentState) -> AgentState:
    def run(s: AgentState) -> dict:
        embeddings = embed_texts(s["chunks"], task_type="RETRIEVAL_DOCUMENT")
        store = VectorStore()
        store.build(s["chunks"], embeddings)
        return {"vector_store_path": store.save(s["selected_paper"]["arxiv_id"])}

    return _step(state, "Vector store creation", run)


def summarizer_node(state: AgentState) -> AgentState:
    return _step(
        state,
        "Briefing generation",
        lambda s: {"briefing": generate_briefing(s["selected_paper"], s["paper_text"])},
    )


def qa_node(state: AgentState) -> AgentState:
    question = state.get("question")
    if not question:
        return {**state, "answer": None}

    def run(s: AgentState) -> dict:
        history = list(s.get("conversation_history", []))
        store = VectorStore()
        store.load(s["vector_store_path"])
        query_vec = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
        chunks = [chunk for chunk, _ in store.search(query_vec, top_k=5)]
        answer = answer_question(question, chunks, history=history)
        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        return {"answer": answer, "conversation_history": history}

    return _step(state, "Question answering", run)


def _route_or_end(state: AgentState) -> str:
    return "error" if state.get("error") else "next"


def _route_after_summarizer(state: AgentState) -> str:
    if state.get("error"):
        return "error"
    return "qa" if state.get("question") else "end"


def build_graph():
    graph = StateGraph(AgentState)

    pipeline = [
        ("query_understanding", query_node),
        ("arxiv_retrieval", retrieval_node),
        ("pdf_download", download_node),
        ("pdf_parser", parse_node),
        ("chunking", chunk_node),
        ("vector_store", vector_node),
        ("summarizer", summarizer_node),
    ]

    for name, node in pipeline:
        graph.add_node(name, node)
    graph.add_node("qa", qa_node)

    graph.set_entry_point(pipeline[0][0])

    for (current, _), (nxt, _) in zip(pipeline, pipeline[1:]):
        graph.add_conditional_edges(current, _route_or_end, {"next": nxt, "error": END})

    graph.add_conditional_edges(
        "summarizer",
        _route_after_summarizer,
        {"qa": "qa", "end": END, "error": END},
    )
    graph.add_edge("qa", END)

    return graph.compile()
