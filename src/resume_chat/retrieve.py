import numpy as np
from pydantic import BaseModel

from resume_chat.chunk import Chunk, chunk_pages
from resume_chat.embed import embed_texts
from resume_chat.ingest import load_pdf


class SearchResult(BaseModel):
    chunk: Chunk
    score: float


def cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    dots = doc_vecs @ query_vec
    query_norm = np.linalg.norm(query_vec)
    doc_norms = np.linalg.norm(doc_vecs, axis=1)
    denom = np.maximum(doc_norms * query_norm, 1e-10)
    return dots / denom


def vector_search(
    query: str,
    chunks: list[Chunk],
    doc_vecs: np.ndarray,
    top_k: int = 5,
) -> list[SearchResult]:
    if not chunks or len(chunks) != len(doc_vecs):
        raise ValueError("chunks and doc_vecs must be non-empty and match in length")

    query_vec = embed_texts([query])[0]
    scores = cosine_similarity(query_vec, doc_vecs)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results: list[SearchResult] = []
    for idx in top_indices:
        results.append(SearchResult(chunk=chunks[idx], score=float(scores[idx])))
    return results


if __name__ == "__main__":
    pages = load_pdf("data/resume.pdf")
    chunks = chunk_pages(pages)
    doc_vecs = embed_texts([c.text for c in chunks])
    results = vector_search("Jason 做過什麼風控系統？", chunks, doc_vecs, top_k=3)
    for r in results:
        print(f"{r.score:.3f} | 第 {r.chunk.page_number} 頁 | {r.chunk.text[:80]}")