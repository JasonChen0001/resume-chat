from pathlib import Path

import numpy as np
import pytest

from resume_chat.app import SAMPLE_QUESTIONS
from resume_chat.chunk import Chunk
from resume_chat.eval import _keyword_hit, _normalize, load_eval_cases
from resume_chat.generate import _extract_cited_pages
from resume_chat.retrieve import (
    SearchResult,
    bm25_search,
    cosine_similarity,
    expand_query_tokens,
    hybrid_search,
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
    assert expand_query_tokens(["技能"]) == ["技能", "專長", "擅長"]
    assert expand_query_tokens(["專案"]) == ["專案", "作品"]


def test_keyword_hit_supports_exact_and_alias_match() -> None:
    assert _keyword_hit("創立", "Jason 創立了漫豚豚冰坊 [第 1 頁]。")
    assert _keyword_hit("創立", "漫豚豚冰坊的創辦人為 Jason [第 1 頁]。")
    assert not _keyword_hit("創立", "Jason 是漫豚豚的營運長 [第 1 頁]。")
    assert not _keyword_hit("OCPJP", "漫豚豚冰坊的創辦人為 Jason [第 1 頁]。")


def test_extract_cited_pages_parses_multi_page_brackets() -> None:
    text = (
        "大聯大專案 [第 3 頁, 第 7 頁]，另見 [第 1 頁、第 2 頁] 與 [Page 5, Page 6]。"
    )

    assert _extract_cited_pages(text) == [1, 2, 3, 5, 6, 7]


def test_sidebar_key_sample_questions_are_covered_in_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    eval_questions = {case.question for case in load_eval_cases("eval/questions.json")}
    required_samples = {
        SAMPLE_QUESTIONS["zh"][0],
        SAMPLE_QUESTIONS["zh"][1],
        SAMPLE_QUESTIONS["zh"][2],
        SAMPLE_QUESTIONS["zh"][4],
    }

    assert required_samples.issubset(eval_questions)


def test_hybrid_search_adds_adjacent_chunks_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        Chunk(source="resume.pdf", page_number=1, chunk_index=i, text=f"段落{i}")
        for i in range(6)
    ]
    hits = [SearchResult(chunk=chunks[i], score=1.0) for i in (0, 3, 4)]
    monkeypatch.setattr(
        "resume_chat.retrieve.vector_search", lambda *args, **kwargs: hits
    )
    monkeypatch.setattr("resume_chat.retrieve.bm25_search", lambda *args, **kwargs: [])

    results = hybrid_search("測試", chunks, np.zeros((6, 2)), top_k=2)

    assert [r.chunk.chunk_index for r in results] == [0, 1, 2, 3, 4]
    assert [r.score for r in results] == [1 / 61, 0.0, 0.0, 1 / 62, 1 / 63]


def test_normalize_treats_full_width_tilde_as_half_width() -> None:
    assert _keyword_hit("5~8人", "Jason 管理 5～8 人團隊 [第 3 頁]。")
    assert _keyword_hit("2020/7~2025/7", "任期 2020/7～2025/7 [第 3 頁]。")
    assert not _keyword_hit("5~8人", "管理 58 人團隊 [第 3 頁]。")
    assert _keyword_hit("2020/7~2025/7", "任期 2020/7 至 2025/7 [第 3 頁]。")
    assert _keyword_hit("2020/7~2025/7", "任期 2020/7-2025/7 [第 3 頁]。")
    assert _keyword_hit("5~8人", "管理 6 人團隊 [第 3 頁]。")
    assert not _keyword_hit("2020/7~2025/7", "任期 2020/72025/7 [第 3 頁]。")
    assert not _keyword_hit("2020/7~2025/7", "任期 2025/7 至 2020/7 [第 3 頁]。")
    assert not _keyword_hit("2020/7~2025/7", "任期 2020/7 至 2024/7 [第 3 頁]。")
    assert not _keyword_hit("5~8人", "管理 9 人團隊 [第 3 頁]。")


@pytest.mark.parametrize(
    ("hit_text", "expected_ids"),
    [
        ("這一段內容夠長" * 10, [1, 2]),
        ("很短的段落", [0, 1, 2]),
    ],
    ids=["long_hit_same_section_only", "short_hit_keeps_both_sides"],
)
def test_hybrid_search_limits_neighbors_to_same_section(
    monkeypatch: pytest.MonkeyPatch, hit_text: str, expected_ids: list[int]
) -> None:
    texts = ["前一節", hit_text, "同一節的下一段"]
    sections = ["學歷", "工作經驗", "工作經驗"]
    chunks = [
        Chunk(source="resume.pdf", page_number=1, chunk_index=i, text=t, section=s)
        for i, (t, s) in enumerate(zip(texts, sections))
    ]
    hits = [SearchResult(chunk=chunks[1], score=1.0)]
    monkeypatch.setattr(
        "resume_chat.retrieve.vector_search", lambda *args, **kwargs: hits
    )
    monkeypatch.setattr("resume_chat.retrieve.bm25_search", lambda *args, **kwargs: [])

    results = hybrid_search("測試", chunks, np.zeros((3, 2)), top_k=1)

    assert [r.chunk.chunk_index for r in results] == expected_ids
