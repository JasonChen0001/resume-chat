from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from resume_chat import embed


def test_app_opens_and_shows_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_embed(texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 3), dtype=np.float32)

    monkeypatch.setattr(embed, "embed_texts", fake_embed)
    st.cache_resource.clear()
    app_path = Path(__file__).resolve().parents[1] / "src" / "resume_chat" / "app.py"
    try:
        at = AppTest.from_file(str(app_path), default_timeout=30).run()
        assert not at.exception
        assert [t.value for t in at.title] == ["Jason Chen 履歷問答助手"]
        assert len(at.chat_input) == 1
    finally:
        st.cache_resource.clear()


def test_escape_markdown_tildes_keeps_half_width_tilde_literal() -> None:
    from resume_chat.app import escape_markdown_tildes

    assert escape_markdown_tildes("管理5~8人 | 2020/7~2025/7") == (
        "管理5\\~8人 | 2020/7\\~2025/7"
    )
    assert escape_markdown_tildes("**粗體** 與 [連結](https://example.com)") == (
        "**粗體** 與 [連結](https://example.com)"
    )
    assert escape_markdown_tildes("5～8 人") == "5～8 人"


def test_history_and_snippets_escape_tildes_only_for_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_embed(texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 3), dtype=np.float32)

    monkeypatch.setattr(embed, "embed_texts", fake_embed)
    st.cache_resource.clear()
    app_path = Path(__file__).resolve().parents[1] / "src" / "resume_chat" / "app.py"
    history = [
        {"role": "user", "content": "管理5~8人是哪段期間？"},
        {
            "role": "assistant",
            "content": "管理5~8人，任期 2020/7~2025/7 [第 3 頁]",
            "sources": [3],
            "meta": "",
            "snippets": [
                {"page": 3, "score": 0.03, "text": "管理5~8人 | 2020/7~2025/7"}
            ],
        },
    ]
    try:
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.session_state["messages"] = history
        at.run()
        assert not at.exception
        shown = [m.value for m in at.markdown]
        assert "管理5\\~8人是哪段期間？" in shown
        assert "管理5\\~8人，任期 2020/7\\~2025/7 [第 3 頁]" in shown
        assert any("管理5\\~8人 | 2020/7\\~2025/7" in v for v in shown)
        stored = at.session_state["messages"]
        assert stored[1]["content"] == "管理5~8人，任期 2020/7~2025/7 [第 3 頁]"
        assert stored[1]["snippets"][0]["text"] == "管理5~8人 | 2020/7~2025/7"
    finally:
        st.cache_resource.clear()
