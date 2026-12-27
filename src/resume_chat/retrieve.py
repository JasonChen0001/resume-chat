import bm25s
import jieba
import numpy as np
from pydantic import BaseModel

from resume_chat.chunk import Chunk, chunk_pages
from resume_chat.embed import embed_texts
from resume_chat.ingest import load_pdf

CUSTOM_TERMS = (
    "大聯大",
    "漫豚豚",
    "岱妮蠶絲",
    "趣遊科技",
    "南台科技大學",
    "雙溪高中",
    "重訓",
    "微服務",
    "自動化測試",
    "回歸測試",
    "效能測試",
    "信用額度監控系統",
    "ocpjp",
    "toeic",
    "bulats",
    "scrum",
    "agile",
    "rag",
    "bm25",
    "rrf",
    "power automate",
    "daily standup",
    "sprint",
    "streamlit",
    "azure devops",
    "github actions",
    "t-sql",
    "執行計劃",
    "索引",
    "ocjp",
    "appium",
    "資格認證",
)

STOPWORDS = frozenset(
    {
        "jason",
        "的",
        "了",
        "是",
        "在",
        "有",
        "嗎",
        "呢",
        "什麼",
        "哪些",
        "請問",
        "?",
        "？",
        "，",
        "。",
        "、",
    }
)

for _term in CUSTOM_TERMS:
    jieba.add_word(_term)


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


def tokenize(text: str) -> list[str]:
    return [
        w.strip()
        for w in jieba.lcut(text.lower())
        if w.strip() and w.strip() not in STOPWORDS
    ]


QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "證照": ("資格認證",),
    "技能": ("專長", "擅長"),
    "專案": ("作品",),
}

NEIGHBOR_WINDOW = 1
SHORT_CHUNK_CHARS = 50


def expand_query_tokens(tokens: list[str]) -> list[str]:
    extras: list[str] = []
    for token in tokens:
        for synonym in QUERY_SYNONYMS.get(token, ()):
            if synonym not in tokens and synonym not in extras:
                extras.append(synonym)
    return tokens + extras


def bm25_search(
    query: str,
    chunks: list[Chunk],
    top_k: int = 5,
) -> list[SearchResult]:
    query_tokens = expand_query_tokens(tokenize(query))
    if not chunks or not query_tokens:
        return []

    corpus_tokens = [tokenize(c.text) for c in chunks]
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)
    indices, scores = retriever.retrieve(
        [query_tokens],
        k=min(top_k, len(chunks)),
        show_progress=False,
    )

    results: list[SearchResult] = []
    for idx, score in zip(indices[0], scores[0]):
        if score > 0:
            results.append(SearchResult(chunk=chunks[int(idx)], score=float(score)))
    return results


def hybrid_search(
    query: str,
    chunks: list[Chunk],
    doc_vecs: np.ndarray,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[SearchResult]:
    candidate_k = min(top_k * 2, len(chunks))
    vec_results = vector_search(query, chunks, doc_vecs, top_k=candidate_k)
    bm25_results = bm25_search(query, chunks, top_k=candidate_k)

    rrf_scores: dict[int, float] = {}
    chunk_by_id = {c.chunk_index: c for c in chunks}

    for result_list in (vec_results, bm25_results):
        for rank, item in enumerate(result_list, start=1):
            cid = item.chunk.chunk_index
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    expanded: dict[int, float] = {}
    for cid, _ in ranked:
        hit = chunk_by_id[cid]
        for neighbor_id in range(cid - NEIGHBOR_WINDOW, cid + NEIGHBOR_WINDOW + 1):
            neighbor = chunk_by_id.get(neighbor_id)
            if neighbor is None or neighbor.source != hit.source:
                continue
            if neighbor.section == hit.section or len(hit.text) < SHORT_CHUNK_CHARS:
                expanded[neighbor_id] = rrf_scores.get(neighbor_id, 0.0)
    return [
        SearchResult(chunk=chunk_by_id[cid], score=score)
        for cid, score in expanded.items()
    ]


if __name__ == "__main__":
    pages = load_pdf("data/resume.pdf")
    chunks = chunk_pages(pages)
    doc_vecs = embed_texts([c.text for c in chunks])

    for query in ["Jason 做過什麼風控系統？", "OCJP"]:
        print(f"\n=== 問題：{query} ===")
        for r in hybrid_search(query, chunks, doc_vecs, top_k=3):
            print(f"{r.score:.4f} | 第 {r.chunk.page_number} 頁 | {r.chunk.text[:80]}")
