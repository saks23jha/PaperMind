from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pymupdf
from curl_cffi import requests

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/)?(\d{4}\.\d{4,5}(?:v\d+)?)",
    re.IGNORECASE,
)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def understand_query(user_query: str) -> tuple[str, str | None]:
    query = user_query.strip()
    if not query:
        raise ValueError("Query cannot be empty.")

    match = ARXIV_ID_RE.search(query)
    if match:
        return "paper", match.group(1)
    return "topic", None


def _parse_entry(entry: ET.Element) -> dict:
    def text(tag: str) -> str:
        return " ".join(entry.findtext(tag, default="", namespaces=ATOM_NS).split())

    arxiv_url = text("atom:id")
    pdf_url = next(
        (
            link.attrib.get("href", "")
            for link in entry.findall("atom:link", ATOM_NS)
            if link.attrib.get("title") == "pdf"
        ),
        "",
    )

    return {
        "title": text("atom:title"),
        "authors": [
            " ".join(a.findtext("atom:name", default="", namespaces=ATOM_NS).split())
            for a in entry.findall("atom:author", ATOM_NS)
        ],
        "abstract": text("atom:summary"),
        "arxiv_id": arxiv_url.rstrip("/").split("/")[-1],
        "published": text("atom:published"),
        "pdf_url": pdf_url,
        "arxiv_url": arxiv_url,
        "categories": [
            c.attrib.get("term", "")
            for c in entry.findall("atom:category", ATOM_NS)
        ],
    }


def fetch_paper(query_type: str, query: str, arxiv_id: str | None = None) -> dict:
    if query_type == "paper":
        if not arxiv_id:
            raise ValueError("arxiv_id is required when query_type is 'paper'.")
        params = {"id_list": arxiv_id}
    elif query_type == "topic":
        params = {"search_query": f"all:{query}", "start": 0, "max_results": 5}
    else:
        raise ValueError(f"Unsupported query type: {query_type}")

    response = requests.get(
        ARXIV_API_URL,
        params=params,
        impersonate="chrome",
        timeout=30,
    )
    response.raise_for_status()

    root = ET.fromstring(response.content)
    entries = root.findall("atom:entry", ATOM_NS)
    if not entries:
        raise RuntimeError(f"No paper found on arXiv for: {arxiv_id or query}")

    paper = _parse_entry(entries[0])
    if not paper["pdf_url"]:
        raise RuntimeError(f"No PDF link found for arXiv paper: {paper['arxiv_id']}")
    return paper


def download_pdf(pdf_url: str, arxiv_id: str) -> str:
    pdf_path = DATA_DIR / f"{arxiv_id.replace('/', '_')}.pdf"
    if pdf_path.exists():
        return str(pdf_path)

    response = requests.get(pdf_url, impersonate="chrome", timeout=60)
    response.raise_for_status()

    if not response.content.startswith(b"%PDF"):
        raise RuntimeError("Downloaded content is not a valid PDF.")

    pdf_path.write_bytes(response.content)
    return str(pdf_path)


def parse_pdf(pdf_path: str) -> str:
    with pymupdf.open(pdf_path) as doc:
        pages = [text.strip() for page in doc if (text := page.get_text("text")).strip()]

    if not pages:
        raise RuntimeError("No text could be extracted from the PDF.")
    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> list[str]:
    words = text.split()
    if not words:
        raise ValueError("Cannot chunk empty text.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    step = chunk_size - chunk_overlap
    return [
        " ".join(words[i : i + chunk_size])
        for i in range(0, len(words), step)
        if i == 0 or i + chunk_overlap < len(words)
    ]
