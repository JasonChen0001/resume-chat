from pathlib import Path

import numpy as np
import pytest

from resume_chat.app import TOP_K
from resume_chat.chunk import Chunk, chunk_pages
from resume_chat.embed import embed_texts
from resume_chat.eval import DEFAULT_TOP_K, load_eval_cases, missing_context_keywords
from resume_chat.ingest import load_pdf
from resume_chat.retrieve import hybrid_search

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def knowledge_base() -> tuple[list[Chunk], np.ndarray]:
    pages = load_pdf(str(ROOT / "data" / "resume.pdf"))
    chunks = chunk_pages(pages)
    return chunks, embed_texts([c.text for c in chunks])


@pytest.mark.parametrize("top_k", sorted({DEFAULT_TOP_K, TOP_K}))
def test_retrieval_contains_all_expected_keywords(
    knowledge_base: tuple[list[Chunk], np.ndarray],
    top_k: int,
) -> None:
    chunks, doc_vecs = knowledge_base
    cases = load_eval_cases(str(ROOT / "eval" / "questions.json"))
    answerable = [c for c in cases if not c.unanswerable]
    assert answerable

    failures: list[str] = []
    for c in answerable:
        results = hybrid_search(c.question, chunks, doc_vecs, top_k=top_k)
        missing = missing_context_keywords(c, results)
        if missing:
            failures.append(f"Q{c.id}: missing={missing}")

    assert not failures, f"top_k={top_k}\n" + "\n".join(failures)
