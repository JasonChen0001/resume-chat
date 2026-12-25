# Jason Chen 履歷問答 RAG

用自然語言詢問 Jason 的經歷。系統從履歷找出相關段落，由 Gemini 附上頁碼回答；履歷沒寫的事會直接說找不到。

**Live demo：** [https://jason-chen-resume.streamlit.app](https://jason-chen-resume.streamlit.app)

## 專案概述

這是一個履歷問答 RAG。檢索用 **Hybrid Retrieval（BM25 + 向量，以 RRF 融合名次）**，生成用 **Gemini**，每個重點都附頁碼。資料庫裡沒有的內容會拒絕回答，而不是補一個看起來合理的答案。

上線版本同時包含：

- **Prompt Injection Defense-in-Depth**：入口檢查、提示詞隔離、沒有檢索結果就不呼叫模型。
- **Sliding-window rate limiting**：同一工作階段每 60 秒最多 10 次提問。
- **可觀測性**：每個回答顯示延遲、輸入／輸出 token 與模型名稱。

Embeddings 在本機用 fastembed 計算，不打付費 embedding API。執行成本是 **NT$0**（Google AI Studio 免費額度 + Streamlit Community Cloud）。

## 架構

索引先把 PDF 變成可檢索的段落與向量；提問時先過 guard，再混合檢索，最後才生成。

```mermaid
flowchart LR
    PDF[(resume.pdf)] --> ingest[ingest.py]
    ingest --> chunk[chunk.py]
    chunk --> embed[embed.py]
    embed --> retrieve[retrieve.py]
    user[使用者問題] --> guard[guard.py]
    guard --> retrieve
    retrieve --> generate[generate.py]
    generate --> app[app.py]
```

| 模組 | 職責 |
| --- | --- |
| `ingest.py` | 用 pypdf 把每一頁抽成文字 |
| `chunk.py` | 固定視窗切段（500 字、重疊 100 字） |
| `embed.py` | 本地多語模型 `paraphrase-multilingual-MiniLM-L12-v2` |
| `retrieve.py` | 向量 cosine、BM25（jieba + 自訂詞典 + 停用詞 + 查詢同義詞）、RRF 融合 |
| `guard.py` | 空白／過長／注入語句檢查，以及滑動視窗限流 |
| `generate.py` | Gemini 只依檢索段落回答，並標註頁碼 |
| `app.py` | Streamlit 中英文介面；`TOP_K = 7` |

## 評估基準

考題在 `eval/questions.json`：**30 題**（24 題答得出來 + 6 題故意問履歷沒有的陷阱，例如 Rust、薪資、聯絡方式、不存在的證照）。履歷是 8 頁。下列數字是這組考題的實測結果。

| 設定 | Recall | Keyword coverage | Citation | Anti-hallucination | Tokens | 平均延遲 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline（300/60、`top_k=5`） | Recall@5 **95.8%**（23/24） | **70.8%**（17/24） | **95.8%** | **100%**（6/6） | 35,560 | 1.89s |
| Baseline（300/60、`top_k=8`） | Recall@8 **100.0%**（24/24） | **79.2%**（19/24） | **91.7%** | **100%**（6/6） | 51,570 | 2.77s |
| v2.1（500/100、`top_k=5` + 詞典/同義詞） | Recall@5 **100.0%**（24/24） | **95.8%**（23/24） | **100.0%** | **100%**（6/6） | 55,047 | 3.11s |
| v2.1（500/100、`top_k=7`、線上設定） | Recall@7 **100.0%**（24/24） | **100.0%**（24/24） | **100.0%** | **100%**（6/6） | 71,489 | 1.36s |

Recall 只計算 24 題可回答題：前 k 段有沒有蓋到預期頁碼。Keyword coverage 與 Citation 看生成答案是否含指定關鍵字（含小規模別名對照表，例如「創立」亦接受「創辦人」）與頁碼標記。Anti-hallucination 看 6 題不可回答題是否明確表示履歷沒有這項資訊。已回答的題目引用率是 100%；拒絕回答時不會印出頁碼。

## 設計取捨

**混合檢索，而不是只做向量搜尋。** 向量擅長改寫（問「老闆」，履歷寫「創立」）。BM25 擅長專有名詞與證照代號（OCPJP、Jenkins、T-SQL）。兩邊的分數尺度不同，所以用 Reciprocal Rank Fusion 融的是名次，不是原始分數。只做向量時，稀有關鍵字容易被語意相近的職涯段落擠掉。

1. **Chunking 甜蜜點實驗。** 300/60 → 95.8%，500/100 → 100.0%，600/120 → 95.8%。再加上自訂詞典、停用詞與查詢同義詞，30 題基準在 `top_k=5` 達到 Recall@5 100%、Keyword coverage 95.8%；上線 `app.py` 採 `TOP_K = 7`，實測 Keyword coverage 達 100.0%（24/24），避免中英文自傳重複段落佔滿前 5 名，確保跨頁彙整（第 5–6 頁證照與第 8 頁 AI 行銷短影音）一次列齊。 → 100.0%，600/120 → 95.8%。再加上自訂詞典與停用詞，30 題基準在 `top_k=5` 達到 Recall@5 100%、Keyword coverage 95.8%。上線 `app.py` 採 `TOP_K = 7`，避免中英文自傳重複段落佔滿前 5 名，確保跨頁彙整（含第 8 頁 AI 行銷短影音）一次列齊。
2. **為什麼暫不上重型 Cross-Encoder Reranker。** 雖然 Anthropic 研究顯示混合檢索加 Reranker 可再降檢索失誤率，但多語 Cross-Encoder 模型本身需佔用 0.6–1.1 GB RAM，在 Streamlit Community Cloud 免費方案（約 1 GB RAM）上容易 OOM。先以零額外記憶體成本的詞典、停用詞與切段調校達成 100% Recall@5 與 95.8% 關鍵字覆蓋，守住免費主機穩定性。

**LangChain 只當薄薄一層 LLM wrapper。** 程式只呼叫 `ChatGoogleGenerativeAI`。切段、BM25、向量、RRF、guard 都是自己寫的，方便測試，也方便在面試時講清楚每一段在做什麼。

**Prompt Injection 三層 Defense-in-Depth。**

1. **入口**：`validate_question` 擋空白、超過 500 字，以及中英注入語句（不分大小寫），例如 `ignore previous`、`系統提示`。
2. **提示詞**：系統規則與 `<question>` 分開；題目裡要求改規則、換角色或洩漏提示詞的內容會被忽略。
3. **檢索約束**：沒有命中段落就不呼叫模型，直接回答「履歷中沒有提到這項資訊」；有命中也只能根據 `<context>` 作答，並標頁碼。

限流是另一件事：它控制頻率與免費額度，不負責判斷句子是不是注入。

**`@st.cache_resource` 與 `st.session_state`。** 讀 PDF、切段、embedding 很貴，而且每位訪客都一樣，所以用 `cache_resource` 在行程內只做一次。對話紀錄與 `RateLimiter` 屬於個人工作階段，放在 `session_state`，避免 A 的額度或對話跑進 B 的畫面。

**NT$0。** 向量在本機算；生成走 Google AI Studio 免費額度（`gemini-3.5-flash-lite`）；網站放在 Streamlit Community Cloud。

## Quickstart

需求：Python 3.12 與 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
```

在專案根目錄建立 `.env`（此檔已在 `.gitignore`，不要提交）：

```bash
GEMINI_API_KEY=your_key_here
```

```bash
uv run streamlit run src/resume_chat/app.py
uv run python -m resume_chat.eval
uv run pytest
```

`resume_chat.eval` 預設只跑檢索（`top_k=5`）。加上 `--with-llm` 才會呼叫 Gemini，計算關鍵字覆蓋、引用率、抗幻覺、token 與延遲。第一次 embedding 會下載本地模型。

## 下一步（第二週）

- **LLM / Transformer 基礎**：注意力機制、預訓練、fine-tuning，以及什麼時候該繼續用 RAG、什麼時候才值得微調。
