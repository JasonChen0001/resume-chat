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
| `chunk.py` | 固定視窗切段（300 字、重疊 60 字） |
| `embed.py` | 本地多語模型 `paraphrase-multilingual-MiniLM-L12-v2` |
| `retrieve.py` | 向量 cosine、BM25（jieba）、RRF 融合 |
| `guard.py` | 空白／過長／注入語句檢查，以及滑動視窗限流 |
| `generate.py` | Gemini 只依檢索段落回答，並標註頁碼 |
| `app.py` | Streamlit 介面；`TOP_K = 7` |

## 評估基準

考題在 `eval/questions.json`：**25 題**（20 題答得出來 + 5 題故意問履歷沒有的陷阱，例如 Rust、薪資、聯絡方式、不存在的證照）。下列數字是這組考題的實測結果。

| top_k | Recall | Keyword coverage | Citation | Anti-hallucination | Tokens | 平均延遲 |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | Recall@3 **90.0%**（18/20） | **80.0%**（16/20） | **100%** | **100%**（5/5） | 22,409 | 1.69s |
| 5 | Recall@5 **95.0%**（19/20） | **95.0%**（19/20） | **95.0%** | **100%**（5/5） | 31,713（約 1,269/題） | 2.31s |
| 10 | Recall@10 **100.0%**（20/20） | **95.0%**（19/20） | **100%** | **100%**（5/5） | 53,842（約 2,154/題） | 1.59s |

Recall 只計算 20 題可回答題：前 k 段有沒有蓋到預期頁碼。Keyword coverage 與 Citation 看生成答案是否含指定關鍵字與頁碼標記。Anti-hallucination 看 5 題不可回答題是否明確表示履歷沒有這項資訊。

## 設計取捨

**混合檢索，而不是只做向量搜尋。** 向量擅長改寫（問「老闆」，履歷寫「創立」）。BM25 擅長專有名詞與證照代號（OCPJP、Jenkins、T-SQL）。兩邊的分數尺度不同，所以用 Reciprocal Rank Fusion 融的是名次，不是原始分數。只做向量時，稀有關鍵字容易被語意相近的職涯段落擠掉。

**`app.py` 的 `TOP_K = 8`。** k=3 的關鍵字覆蓋只有 80%，跨頁摘要不夠。k=5 的 Recall 與關鍵字到 95%，但引用率掉到 95%，延遲 2.31 秒。k=10 的 Recall 是 100%，token 卻到約 2,154/題。8 落在中間：跨頁摘要（含第 7 頁 AI 短影音）進得了 context，回應大約 1.5 秒，也比較不會把免費額度一次燒完。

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

- **Cross-Encoder Reranker**：在 RRF 候選上重排，把真正相關的段落和擦邊段落拉開。
- **jieba 自訂詞典**：讓大聯大、漫豚豚、OCPJP 這類履歷專有名詞切得更穩。
- **LLM / Transformer 基礎**：注意力機制、預訓練、fine-tuning，以及什麼時候該繼續用 RAG、什麼時候才值得微調。
