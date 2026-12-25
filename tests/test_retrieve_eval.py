from pathlib import Path

import numpy as np
import pytest

from resume_chat.chunk import Chunk
from resume_chat.eval import _keyword_hit, _normalize, load_eval_cases
from resume_chat.generate import _extract_cited_pages
from resume_chat.retrieve import (
    bm25_search,
    cosine_similarity,
    expand_query_tokens,
    tokenize,
)


def test_cosine_similarity_known_angles() -> None:
    query = np.array([1.0, 0.0], dtype=np.float32)
    docs = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-2.0, 0.0],
        ],
        dtype=np.float32,
    )

    scores = cosine_similarity(query, docs)

    assert scores.shape == (3,)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(-1.0)


def test_cosine_similarity_ignores_magnitude_and_zero_vectors() -> None:
    query = np.array([4.0, 0.0], dtype=np.float32)
    docs = np.array([[0.5, 0.0], [0.0, 0.0]], dtype=np.float32)

    scores = cosine_similarity(query, docs)

    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)


def test_load_eval_cases_has_answerable_and_trap_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    cases = load_eval_cases("eval/questions.json")

    answerable = [case for case in cases if not case.unanswerable]
    unanswerable = [case for case in cases if case.unanswerable]

    assert len(cases) >= 25
    assert len(answerable) >= 20
    assert len(unanswerable) >= 5
    assert cases[0].question
    assert answerable[0].expected_pages
    assert all(case.expected_pages == [] for case in unanswerable)
    assert all(case.expected_keywords == [] for case in unanswerable)


def test_tokenize_lowercases_and_drops_blank_tokens() -> None:
    tokens = tokenize("  OCPJP 與 Python ")

    assert tokens
    assert all(token == token.lower() and token.strip() for token in tokens)
    assert "ocpjp" in tokens
    assert "python" in tokens
    assert tokenize("   ") == []


def test_bm25_search_ranks_keyword_chunk_first() -> None:
    chunks = [
        Chunk(
            source="resume.pdf",
            page_number=2,
            chunk_index=0,
            text="信用額度風控系統用來降低呆帳",
        ),
        Chunk(
            source="resume.pdf",
            page_number=6,
            chunk_index=1,
            text="興趣是看職棒、重訓與騎車",
        ),
    ]

    results = bm25_search("呆帳與信用額度", chunks, top_k=2)

    assert results
    assert results[0].chunk.chunk_index == 0
    assert results[0].chunk.page_number == 2
    assert results[0].score > 0


def test_bm25_search_empty_query_or_corpus() -> None:
    chunks = [
        Chunk(source="resume.pdf", page_number=1, chunk_index=0, text="Python 與 Java"),
    ]

    assert bm25_search("   ", chunks) == []
    assert bm25_search("Python", []) == []


def test_tokenize_filters_stopwords_and_keeps_custom_terms() -> None:
    tokens = tokenize("Jason 在大聯大做過什麼？興趣是重訓嗎")

    assert "jason" not in tokens
    assert "嗎" not in tokens
    assert "什麼" not in tokens
    assert "在" not in tokens
    assert "是" not in tokens
    assert "大聯大" in tokens
    assert "重訓" in tokens


def test_normalize_strips_whitespace_and_lowercases() -> None:
    assert _normalize("  OCPJP\n  Java\t證照  ") == "ocpjpjava證照"
    assert _normalize("Power Automate") == "powerautomate"


def test_extract_cited_pages_parses_bilingual_citations() -> None:
    text = "負責風控 [第 8 頁]，也做過測試 [Page 1]。再次提到 [第 8 頁] 與 [Page 3]。"

    assert _extract_cited_pages(text) == [1, 3, 8]
    assert _extract_cited_pages("履歷中沒有提到這項資訊。") == []
    assert (
        _extract_cited_pages("This information is not mentioned in the resume.") == []
    )


def test_expand_query_tokens_adds_synonyms_without_duplicates() -> None:
    assert expand_query_tokens(["證照"]) == ["證照", "資格認證"]
    assert expand_query_tokens(["證照", "資格認證"]) == ["證照", "資格認證"]
    assert expand_query_tokens(["python"]) == ["python"]


def test_keyword_hit_supports_exact_and_alias_match() -> None:
    assert _keyword_hit("創立", "Jason 創立了漫豚豚冰坊 [第 1 頁]。")
    assert _keyword_hit("創立", "漫豚豚冰坊的創辦人為 Jason [第 1 頁]。")
    assert not _keyword_hit("創立", "Jason 是漫豚豚的營運長 [第 1 頁]。")
    assert not _keyword_hit("OCPJP", "漫豚豚冰坊的創辦人為 Jason [第 1 頁]。")
