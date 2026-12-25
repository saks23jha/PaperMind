from pathlib import Path

import faiss
import numpy as np

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def _normalize(vectors: list[list[float]]) -> np.ndarray:
    arr = np.array(vectors, dtype="float32")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    faiss.normalize_L2(arr)
    return arr


def _store_dir(name_or_path: str) -> Path:
    path = Path(name_or_path)
    return path if path.exists() else DATA_DIR / name_or_path.replace("/", "_")


class VectorStore:
    def __init__(self):
        self.index = None
        self.chunks: list[str] = []

    def build(self, chunks: list[str], embeddings: list[list[float]]) -> None:
        if not chunks:
            raise ValueError("Cannot build vector store from empty chunks.")
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match.")

        self.chunks = chunks
        vectors = _normalize(embeddings)
        # Inner product on normalized vectors equals cosine similarity.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[tuple[str, float]]:
        if self.index is None:
            raise RuntimeError("Vector store has not been built or loaded.")

        query_vec = _normalize([query_embedding])
        if query_vec.shape[1] != self.index.d:
            raise RuntimeError("Vector store dimension mismatch. Please re-analyze the paper.")

        scores, indices = self.index.search(query_vec, min(top_k, len(self.chunks)))
        return [
            (self.chunks[idx], float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx != -1
        ]

    def save(self, name: str) -> str:
        if self.index is None:
            raise RuntimeError("Cannot save an empty vector store.")

        store_dir = DATA_DIR / name.replace("/", "_")
        store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(store_dir / "index.faiss"))
        np.save(store_dir / "chunks.npy", np.array(self.chunks, dtype=object), allow_pickle=True)
        return str(store_dir)

    def load(self, name_or_path: str) -> None:
        store_dir = _store_dir(name_or_path)
        index_path = store_dir / "index.faiss"
        chunks_path = store_dir / "chunks.npy"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"Vector store not found at {store_dir}")

        self.index = faiss.read_index(str(index_path))
        self.chunks = np.load(chunks_path, allow_pickle=True).tolist()
