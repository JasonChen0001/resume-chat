from pathlib import Path

import numpy as np
import streamlit as st

from resume_chat.chunk import Chunk, chunk_pages
from resume_chat.embed import embed_texts
from resume_chat.generate import generate_answer
from resume_chat.guard import RateLimiter, validate_question
from resume_chat.ingest import load_pdf
from resume_chat.retrieve import hybrid_search

RESUME_PATH = Path(__file__).resolve().parents[2] / "data" / "resume.pdf"
TOP_K = 8
RATE_LIMIT_MAX_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60

SAMPLE_QUESTIONS = (
    "Jason 在大聯大控股負責過哪些專案？",
    "Jason 有哪些 AI 專案或實作經驗？",
    "漫豚豚冰坊的創業經驗學到了什麼？",
    "Jason 擅長的技術與工具是什麼？",
)

PROJECT_VIDEOS = (
    ("Grok Bot 協作店面營運（漫豚豚）", "https://youtube.com/shorts/DNHmgRyVfWM"),
    ("AI 行銷部短影音：豪華冰淇淋豆花", "https://youtube.com/shorts/7-7dcT638tg"),
    (
        "AI 行銷部短影音：今天有點冷，好想吃點熱的",
        "https://youtube.com/shorts/6SAqwQBh02o",
    ),
)


@st.cache_resource(show_spinner="正在載入履歷與語意索引...")
def load_knowledge_base() -> tuple[list[Chunk], np.ndarray]:
    pages = load_pdf(str(RESUME_PATH))
    chunks = chunk_pages(pages, chunk_size=300, overlap=60)
    doc_vecs = embed_texts([c.text for c in chunks])
    return chunks, doc_vecs


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "rate_limiter" not in st.session_state:
        st.session_state["rate_limiter"] = RateLimiter(
            max_requests=RATE_LIMIT_MAX_REQUESTS,
            window_seconds=RATE_LIMIT_WINDOW_SECONDS,
        )


def render_sidebar() -> str | None:
    selected_question: str | None = None
    with st.sidebar:
        st.header("關於這份作品")
        st.markdown(
            "使用 **混合檢索（BM25 + 向量 RRF）** 從 Jason 的履歷中找出相關段落，"
            "並由 Gemini 附上頁碼回答；履歷沒寫的資訊會直接說明找不到。"
        )

        st.subheader("快速試問")
        for sample in SAMPLE_QUESTIONS:
            if st.button(sample):
                selected_question = sample

        st.subheader("AI 實作短影音作品")
        for title, url in PROJECT_VIDEOS:
            st.markdown(f"- [{title}]({url})")

        st.divider()
        if st.button("清除對話紀錄"):
            st.session_state["messages"] = []
            st.rerun()

    return selected_question


def render_assistant_details(msg: dict[str, object]) -> None:
    sources = msg.get("sources")
    if isinstance(sources, list) and sources:
        pages_text = "、".join(f"第 {p} 頁" for p in sources)
        st.caption(f"參考頁碼：{pages_text}")

    meta = msg.get("meta")
    if isinstance(meta, str) and meta:
        st.caption(meta)

    snippets = msg.get("snippets")
    if isinstance(snippets, list) and snippets:
        with st.expander("查看檢索到的履歷段落"):
            for item in snippets:
                if isinstance(item, dict):
                    st.markdown(
                        f"**第 {item['page']} 頁**（RRF 分數：{item['score']:.4f}）\n\n"
                        f"{item['text']}"
                    )
                    st.divider()


def main() -> None:
    st.set_page_config(page_title="Jason Chen 履歷問答 RAG", layout="centered")
    st.title("Jason Chen 履歷問答助手")
    st.caption("輸入任何關於 Jason 經歷、技能或專案的問題，系統會附上履歷頁碼回答。")

    init_session_state()
    chunks, doc_vecs = load_knowledge_base()
    selected_question = render_sidebar()

    for msg in st.session_state["messages"]:
        with st.chat_message(str(msg["role"])):
            st.markdown(str(msg["content"]))
            if msg["role"] == "assistant":
                render_assistant_details(msg)

    chat_question = st.chat_input("想問 Jason 什麼？（例如：大聯大的專案經驗）")
    raw_question = chat_question or selected_question
    if not raw_question:
        return

    guard = validate_question(raw_question)
    if not guard.allowed:
        st.warning(guard.reason)
        return

    limiter: RateLimiter = st.session_state["rate_limiter"]
    if not limiter.allow():
        st.warning("提問太頻繁了，請稍候一分鐘再試。")
        return

    clean_q = guard.cleaned_question
    st.session_state["messages"].append({"role": "user", "content": clean_q})
    with st.chat_message("user"):
        st.markdown(clean_q)

    with st.chat_message("assistant"):
        with st.spinner("正在檢索履歷並生成回答..."):
            try:
                results = hybrid_search(clean_q, chunks, doc_vecs, top_k=TOP_K)
                answer = generate_answer(clean_q, results)
            except Exception:  # noqa: BLE001
                st.error(
                    "目前無法取得 AI 回答（可能是系統設定異常、免費額度上限或網路問題），請稍後再試。"
                )
                return

        st.markdown(answer.text)
        total_tokens = answer.input_tokens + answer.output_tokens
        meta = (
            f"耗時 {answer.latency_seconds:.2f}s ｜ "
            f"Token：{total_tokens}（輸入 {answer.input_tokens} / 輸出 {answer.output_tokens}）｜ "
            f"模型：{answer.model}"
        )
        snippets = [
            {
                "page": r.chunk.page_number,
                "score": r.score,
                "text": r.chunk.text,
            }
            for r in results
        ]
        assistant_msg: dict[str, object] = {
            "role": "assistant",
            "content": answer.text,
            "sources": answer.sources,
            "meta": meta,
            "snippets": snippets,
        }
        render_assistant_details(assistant_msg)
        st.session_state["messages"].append(assistant_msg)


if __name__ == "__main__":
    main()
