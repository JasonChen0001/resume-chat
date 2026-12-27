import hashlib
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
TOP_K = 7
RATE_LIMIT_MAX_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60

UI_TEXT: dict[str, dict[str, str]] = {
    "zh": {
        "title": "Jason Chen 履歷問答助手",
        "caption": "輸入任何關於 Jason 經歷、技能或專案的問題，系統會附上履歷頁碼回答。",
        "about_header": "關於這份作品",
        "about_body": (
            "使用 **混合檢索（BM25 + 向量 RRF）** 從 Jason 的履歷中找出相關段落，"
            "並由 Gemini 附上頁碼回答；履歷沒寫的資訊會直接說明找不到。"
        ),
        "sample_header": "快速試問",
        "video_header": "AI 實作短影音作品",
        "clear_btn": "清除對話紀錄",
        "chat_placeholder": "想問 Jason 什麼？（例如：大聯大的專案經驗）",
        "rate_limit_warn": "提問太頻繁了，請稍候一分鐘再試。",
        "spinner": "正在檢索履歷並生成回答...",
        "error_msg": "目前無法取得 AI 回答（可能是系統設定異常、免費額度上限或網路問題），請稍後再試。",
        "sources_label": "參考頁碼：",
        "sources_sep": "、",
        "page_fmt": "第 {page} 頁",
        "snippets_expander": "查看檢索到的履歷段落",
        "snippet_header": "**第 {page} 頁**（RRF 分數：{score:.4f}）",
        "meta_fmt": "耗時 {latency:.2f}s ｜ Token：{total}（輸入 {inp} / 輸出 {out}）｜ 模型：{model}",
    },
    "en": {
        "title": "Jason Chen Resume Q&A Assistant",
        "caption": "Ask anything about Jason's experience, skills, or projects. Answers include resume page citations.",
        "about_header": "About This Project",
        "about_body": (
            "Uses **Hybrid Search (BM25 + Vector RRF)** to retrieve relevant resume passages "
            "and Gemini to answer with page citations. Unmentioned facts are explicitly declined."
        ),
        "sample_header": "Quick Questions",
        "video_header": "AI Short Video Demos",
        "clear_btn": "Clear Chat History",
        "chat_placeholder": "Ask about Jason (e.g., What projects did Jason lead at WPG?)",
        "rate_limit_warn": "Too many requests. Please wait a minute and try again.",
        "spinner": "Searching resume and generating answer...",
        "error_msg": "Unable to get an AI response right now (config, free-tier quota, or network issue). Please try again later.",
        "sources_label": "Cited pages: ",
        "sources_sep": ", ",
        "page_fmt": "Page {page}",
        "snippets_expander": "View retrieved resume passages",
        "snippet_header": "**Page {page}** (RRF score: {score:.4f})",
        "meta_fmt": "Latency {latency:.2f}s | Tokens: {total} (in {inp} / out {out}) | Model: {model}",
    },
}

SAMPLE_QUESTIONS: dict[str, tuple[str, ...]] = {
    "zh": (
        "請摘要介紹 Jason 的工作經歷與核心強項？",
        "Jason 在大聯大控股負責過哪些專案？",
        "Jason 有哪些 AI 專案或實作經驗？",
        "漫豚豚冰坊的創業經驗學到了什麼？",
        "Jason 擅長的技術與工具是什麼？",
    ),
    "en": (
        "Give a quick summary of Jason's work experience and core strengths.",
        "What projects did Jason lead at WPG Holdings?",
        "What AI projects or hands-on experience does Jason have?",
        "What did Jason learn from founding his dessert shop?",
        "What technical skills and tools does Jason specialize in?",
    ),
}

PROJECT_VIDEOS: dict[str, tuple[tuple[str, str], ...]] = {
    "zh": (
        ("Grok Bot 協作店面營運（漫豚豚）", "https://youtube.com/shorts/DNHmgRyVfWM"),
        ("AI 行銷部短影音：豪華冰淇淋豆花", "https://youtube.com/shorts/7-7dcT638tg"),
        (
            "AI 行銷部短影音：今天有點冷，好想吃點熱的",
            "https://youtube.com/shorts/6SAqwQBh02o",
        ),
    ),
    "en": (
        ("Grok Bot Store Operations Demo", "https://youtube.com/shorts/DNHmgRyVfWM"),
        (
            "AI Marketing Short: Deluxe Ice Cream Tofu Pudding",
            "https://youtube.com/shorts/7-7dcT638tg",
        ),
        (
            "AI Marketing Short: Craving Something Warm Today",
            "https://youtube.com/shorts/6SAqwQBh02o",
        ),
    ),
}


def escape_markdown_tildes(text: str) -> str:
    return text.replace("~", "\\~")


def _resume_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@st.cache_resource(max_entries=1, show_spinner="Loading resume & semantic index...")
def load_knowledge_base(resume_sha256: str) -> tuple[list[Chunk], np.ndarray]:
    _ = resume_sha256
    pages = load_pdf(str(RESUME_PATH))
    chunks = chunk_pages(pages)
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


def render_sidebar() -> tuple[str, str | None]:
    selected_question: str | None = None
    with st.sidebar:
        picked = st.radio(
            "Language / 語言",
            options=("zh", "en"),
            format_func=lambda code: "繁體中文" if code == "zh" else "English",
            horizontal=True,
        )
        lang = "en" if picked == "en" else "zh"
        t = UI_TEXT[lang]

        st.header(t["about_header"])
        st.markdown(t["about_body"])

        st.subheader(t["sample_header"])
        for sample in SAMPLE_QUESTIONS[lang]:
            if st.button(sample):
                selected_question = sample

        st.subheader(t["video_header"])
        for title, url in PROJECT_VIDEOS[lang]:
            st.markdown(f"- [{title}]({url})")

        st.divider()
        if st.button(t["clear_btn"]):
            st.session_state["messages"] = []
            st.rerun()

    return lang, selected_question


def render_assistant_details(msg: dict[str, object], lang: str) -> None:
    t = UI_TEXT[lang]
    sources = msg.get("sources")
    if isinstance(sources, list) and sources:
        pages_text = t["sources_sep"].join(
            t["page_fmt"].format(page=p) for p in sources
        )
        st.caption(f"{t['sources_label']}{pages_text}")

    meta = msg.get("meta")
    if isinstance(meta, str) and meta:
        st.caption(meta)

    snippets = msg.get("snippets")
    if isinstance(snippets, list) and snippets:
        with st.expander(t["snippets_expander"]):
            for item in snippets:
                if isinstance(item, dict):
                    header = t["snippet_header"].format(
                        page=item["page"],
                        score=item["score"],
                    )
                    st.markdown(
                        f"{header}\n\n{escape_markdown_tildes(str(item['text']))}"
                    )
                    st.divider()


def main() -> None:
    st.set_page_config(page_title="Jason Chen Resume Q&A RAG", layout="centered")
    init_session_state()
    chunks, doc_vecs = load_knowledge_base(_resume_fingerprint(RESUME_PATH))
    lang, selected_question = render_sidebar()
    t = UI_TEXT[lang]

    st.title(t["title"])
    st.caption(t["caption"])

    for msg in st.session_state["messages"]:
        with st.chat_message(str(msg["role"])):
            st.markdown(escape_markdown_tildes(str(msg["content"])))
            if msg["role"] == "assistant":
                render_assistant_details(msg, lang)

    chat_question = st.chat_input(t["chat_placeholder"])
    raw_question = chat_question or selected_question
    if not raw_question:
        return

    guard = validate_question(raw_question)
    if not guard.allowed:
        st.warning(guard.reason)
        return

    limiter: RateLimiter = st.session_state["rate_limiter"]
    if not limiter.allow():
        st.warning(t["rate_limit_warn"])
        return

    clean_q = guard.cleaned_question
    st.session_state["messages"].append({"role": "user", "content": clean_q})
    with st.chat_message("user"):
        st.markdown(escape_markdown_tildes(clean_q))

    with st.chat_message("assistant"):
        with st.spinner(t["spinner"]):
            try:
                results = hybrid_search(clean_q, chunks, doc_vecs, top_k=TOP_K)
                answer = generate_answer(clean_q, results)
            except Exception:  # noqa: BLE001
                st.error(t["error_msg"])
                return

        st.markdown(escape_markdown_tildes(answer.text))
        total_tokens = answer.input_tokens + answer.output_tokens
        meta = t["meta_fmt"].format(
            latency=answer.latency_seconds,
            total=total_tokens,
            inp=answer.input_tokens,
            out=answer.output_tokens,
            model=answer.model,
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
        render_assistant_details(assistant_msg, lang)
        st.session_state["messages"].append(assistant_msg)


if __name__ == "__main__":
    main()
