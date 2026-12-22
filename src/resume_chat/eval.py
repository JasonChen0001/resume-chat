import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from resume_chat.chunk import Chunk, chunk_pages
from resume_chat.embed import embed_texts
from resume_chat.generate import generate_answer
from resume_chat.ingest import load_pdf
from resume_chat.retrieve import hybrid_search


class EvalCase(BaseModel):
    id: int
    question: str
    expected_pages: list[int]
    expected_keywords: list[str]
    unanswerable: bool


def load_eval_cases(path: str) -> list[EvalCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


def evaluate_retrieval(
    cases: list[EvalCase],
    chunks: list[Chunk],
    doc_vecs: np.ndarray,
    top_k: int = 3,
) -> float:
    answerable = [c for c in cases if not c.unanswerable]
    hits = 0
    total = len(answerable)
    for c in answerable:
        results = hybrid_search(c.question, chunks, doc_vecs, top_k=top_k)
        hit_pages = {r.chunk.page_number for r in results}
        if hit_pages & set(c.expected_pages):
            hits += 1
        else:
            print(
                f"MISS Q{c.id}: {c.question} | expected={c.expected_pages}, "
                f"got={sorted(hit_pages)}",
            )
    print(f"Recall@{top_k}: {hits}/{total} ({hits / total:.1%})")
    return hits / total


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def evaluate_generation(
    cases: list[EvalCase],
    chunks: list[Chunk],
    doc_vecs: np.ndarray,
    top_k: int = 3,
) -> None:
    kw_hits = 0
    cite_hits = 0
    safe_hits = 0
    total_tokens = 0
    total_latency = 0.0

    answerable_total = sum(1 for c in cases if not c.unanswerable)
    unanswerable_total = sum(1 for c in cases if c.unanswerable)
    for c in cases:
        results = hybrid_search(c.question, chunks, doc_vecs, top_k=top_k)
        ans = generate_answer(c.question, results)
        total_tokens += ans.input_tokens + ans.output_tokens
        total_latency += ans.latency_seconds
        if c.unanswerable:
            if any(
                p in ans.text.lower()
                for p in ("沒有提到", "並無提及", "未提及", "沒有記載", "not mentioned")
            ):
                safe_hits += 1
            else:
                print(f"HALLUCINATION Q{c.id}: {ans.text}")
        else:
            if all(
                _normalize(kw) in _normalize(ans.text) for kw in c.expected_keywords
            ):
                kw_hits += 1
            else:
                print(f"KW_MISS Q{c.id}: {c.question} | ans={ans.text[:80]}")
            if "[第" in ans.text or "[Page" in ans.text:
                cite_hits += 1
        time.sleep(4.5)
    print(
        f"Keyword coverage: {kw_hits}/{answerable_total} ({kw_hits / answerable_total:.1%})"
    )
    print(
        f"Citation rate:    {cite_hits}/{answerable_total} ({cite_hits / answerable_total:.1%})"
    )
    print(
        f"Anti-hallucination: {safe_hits}/{unanswerable_total} ({safe_hits / unanswerable_total:.1%})"
    )
    print(f"Total tokens:     {total_tokens}")
    print(f"Avg latency:      {total_latency / len(cases):.2f}s")


if __name__ == "__main__":
    pages = load_pdf("data/resume.pdf")
    chunks = chunk_pages(pages)
    doc_vecs = embed_texts([c.text for c in chunks])
    cases = load_eval_cases("eval/questions.json")
    retrieval = evaluate_retrieval(cases, chunks, doc_vecs, top_k=5)

    if "--with-llm" in sys.argv:
        evaluate_generation(cases, chunks, doc_vecs, top_k=5)
