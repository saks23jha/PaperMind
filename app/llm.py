import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = "gemini-3-flash-preview"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
RETRYABLE_ERRORS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to the .env file.")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def _with_retry(fn, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            is_retryable = any(code in str(exc) for code in RETRYABLE_ERRORS)
            if is_retryable and attempt < max_retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
    raise RuntimeError("Gemini request failed after retries.")


def _generate(prompt: str, json_mode: bool = False) -> str:
    client = _get_client()
    config = types.GenerateContentConfig(
        temperature=0.2 if json_mode else None,
        response_mime_type="application/json" if json_mode else None,
    )
    response = _with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=config,
        )
    )
    if not response.text:
        raise RuntimeError("The LLM returned an empty response.")
    return response.text.strip()


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    if not texts:
        return []
    client = _get_client()
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBED_DIM,
    )
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        response = _with_retry(
            lambda b=batch: client.models.embed_content(
                model=EMBED_MODEL,
                contents=b,
                config=config,
            )
        )
        vectors.extend(emb.values for emb in response.embeddings)
    return vectors


def generate_briefing(paper: dict, paper_text: str) -> dict:
    prompt = f"""You are a research paper analysis assistant.
Analyze ONLY the paper content provided below. Do not invent facts or use outside knowledge.

Return valid JSON with exactly these fields:
{{
  "title": "...",
  "authors": ["..."],
  "arxiv_id": "...",
  "published": "...",
  "link": "...",
  "why_it_matters": "...",
  "problem_statement": "...",
  "method": ["...", "..."],
  "key_results": ["...", "..."],
  "limitations": ["...", "..."],
  "follow_up_questions": ["...", "..."]
}}

Requirements:
- why_it_matters: one clear plain-English paragraph.
- problem_statement: what problem the paper addresses.
- method: concise bullet-style items.
- key_results: results or claims explicitly supported by the paper (no fabricated numbers).
- limitations: limitations discussed in the paper; if none are stated, say "The paper does not explicitly state a dedicated limitations section."
- follow_up_questions: 3 useful follow-up questions.

PAPER METADATA:
{json.dumps(paper, indent=2)}

PAPER TEXT:
{paper_text}
"""
    raw = _generate(prompt, json_mode=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("The LLM response was not valid JSON.") from exc


def answer_question(
    question: str,
    chunks: list[str],
    history: list[dict] | None = None,
) -> str:
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if not chunks:
        return "The answer is not stated in the paper."

    context = "\n\n--- PAPER CHUNK ---\n\n".join(chunks)
    history_text = "\n".join(
        f"{item['role']}: {item['content']}" for item in (history or [])[-6:]
    )

    prompt = f"""You are a research paper question-answering assistant.
Answer the user's question using ONLY the paper excerpts below.

Rules:
- Do not use outside knowledge or invent information.
- If the answer is not supported by the excerpts, respond exactly:
  "The answer is not stated in the paper."
- Keep the answer clear, concise, and grounded in evidence.
- Previous conversation may help interpret the question, but is not evidence.

PREVIOUS CONVERSATION:
{history_text}

PAPER EXCERPTS:
{context}

USER QUESTION:
{question}
"""
    return _generate(prompt)
