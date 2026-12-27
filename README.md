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
| `chunk.py` | 依段落標題切段；段落超過 1250 字才再切（重疊 200 字），並記錄每段所屬的段落標題 |
| `embed.py` | 本地多語模型 `paraphrase-multilingual-MiniLM-L12-v2` |
| `retrieve.py` | 向量 cosine、BM25（jieba + 自訂詞典 + 停用詞 + 查詢同義詞）、RRF 融合，再補上同一段落的相鄰段 |
| `guard.py` | 空白／過長／注入語句檢查，以及滑動視窗限流 |
| `generate.py` | Gemini 只依檢索段落回答，並標註頁碼 |
| `app.py` | Streamlit 中英文介面；`TOP_K = 7` |

## 評估基準

考題在 `eval/questions.json`：**35 題**（29 題答得出來 + 6 題故意問履歷沒有的陷阱，例如 Rust、薪資、聯絡方式、不存在的證照）。履歷是 8 頁。

### 目前版本（2026-12-27，35 題，依段落切段）

| 設定 | Context coverage | Recall | Keyword coverage | Citation | Anti-hallucination | Tokens | 平均延遲 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 線上設定 `top_k=7`（含 Gemini 生成） | @7 **100.0%**（29/29） | Recall@7 **100.0%**（29/29） | **96.6%**（28/29） | **100.0%**（29/29） | **100.0%**（6/6） | 142,772 | 2.30s |
| 離線檢索 `top_k=5`（未呼叫 Gemini） | @5 **100.0%**（29/29） | Recall@5 **100.0%**（29/29） | — | — | — | — | — |

- **Context coverage 檢索內容覆蓋率**：29 題可回答題中，檢索回來的段落文字是否包含該題所有指定關鍵字。這是新加的指標，用來分辨「資料沒被檢索到」和「資料有檢索到，但模型沒寫出來」。
- **Recall**：只計算 29 題可回答題，看檢索結果有沒有蓋到預期頁碼。因為會補上相鄰段，實際回傳的段落數可能多於 `top_k`。
- **Keyword coverage 與 Citation**：看生成答案是否含指定關鍵字（含小規模別名對照表，例如「創立」亦接受「創辦人」、「5~8人」亦接受「管理6人」；全形「～」與數字之間的「至」「-」也視為「~」）與頁碼標記。
- **Anti-hallucination**：看 6 題不可回答題是否明確表示履歷沒有這項資訊。
- 離線單元測試 **49 個**全部通過。`top_k=5` 目前只有離線檢索數字，沒有跑 Gemini 生成評估。

**已知限制（Q32）。** Q32「Jason 在大聯大控股負責過哪些專案？」的檢索段落已包含第 3 頁第 6 項「團隊管理」，Context coverage 也通過；但生成答案只列出第 1 到第 5 項（信用額度監控系統、業務報價系統、系統雲端遷移、客服營運流程自動化、研發流程與品質控管），漏掉「團隊管理」，所以這題沒通過關鍵字檢查。Q32 保留原本的關鍵字，不為了分數修改考題。28/29（96.6%）仍高於 90% 的目標。直接問「Jason會團隊管理嗎」時，系統能正確回答漫豚豚冰坊與大聯大的團隊管理經驗。

### 歷史結果（30 題：24 題可回答 + 6 題陷阱，固定視窗切段）

以下是 2026-12-21 至 12-25 期間、改成依段落切段之前的實測，保留作為比較基準。題數和切段方式都和目前版本不同，不能直接和上表比較。

| 設定 | Recall | Keyword coverage | Citation | Anti-hallucination | Tokens | 平均延遲 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline（300/60、`top_k=5`） | Recall@5 **95.8%**（23/24） | **70.8%**（17/24） | **95.8%** | **100%**（6/6） | 35,560 | 1.89s |
| Baseline（300/60、`top_k=8`） | Recall@8 **100.0%**（24/24） | **79.2%**（19/24） | **91.7%** | **100%**（6/6） | 51,570 | 2.77s |
| v2.1（500/100、`top_k=5` + 詞典/同義詞） | Recall@5 **100.0%**（24/24） | **95.8%**（23/24） | **100.0%** | **100%**（6/6） | 55,047 | 3.11s |
| v2.1（500/100、`top_k=7`、線上設定） | Recall@7 **100.0%**（24/24） | **100.0%**（24/24） | **100.0%** | **100%**（6/6） | 71,489 | 1.36s |

當時 Recall 只計算 24 題可回答題。

## 設計取捨

**混合檢索，而不是只做向量搜尋。** 向量擅長改寫（問「老闆」，履歷寫「創立」）。BM25 擅長專有名詞與證照代號（OCPJP、Jenkins、T-SQL）。兩邊的分數尺度不同，所以用 Reciprocal Rank Fusion 融的是名次，不是原始分數。只做向量時，稀有關鍵字容易被語意相近的職涯段落擠掉。

1. **依段落切段，取代固定視窗。** 早期用固定視窗切段做過實驗：300/60 → Recall 95.8%，500/100 → 100.0%，600/120 → 95.8%（30 題歷史結果）。固定視窗是按字數切，不管段落邊界，同一段經歷或清單可能被切成好幾塊。目前 `chunk.py` 先依段落標題（例如「工作經驗」「專長」「自傳」）和標籤結尾行切開，一個段落不超過 1250 字就整段保留；超過才在換行處切開，重疊 200 字，尾巴短於 200 字就併回前一段，後續片段會補上段落標題。每段也記錄所屬段落標題。8 頁履歷目前切成 22 段。
2. **補上同一段落的相鄰段。** RRF 融合後先取前 `top_k` 段，再把每一段前後各 1 段（`NEIGHBOR_WINDOW = 1`）一起帶進 context，條件是同一份文件，而且屬於同一段落標題；命中段本身短於 50 字（`SHORT_CHUNK_CHARS = 50`）時，也允許帶入前後段。這樣清單被切到下一段時仍能一起交給模型，又不會把別的段落硬拉進來。代價是送進模型的文字變多，token 用量會增加。
3. **上線 `TOP_K = 7`。** 沿用先前的設定，避免中英文自傳重複段落佔滿前幾名，讓跨頁內容（例如第 5–6 頁證照、第 8 頁 AI 專案）能一次列齊。
4. **為什麼暫不上重型 Cross-Encoder Reranker。** 雖然 Anthropic 研究顯示混合檢索加 Reranker 可再降檢索失誤率，但多語 Cross-Encoder 模型本身需佔用 0.6–1.1 GB RAM，在 Streamlit Community Cloud 免費方案（約 1 GB RAM）上容易 OOM。目前以零額外記憶體成本的段落切段、相鄰段補齊、詞典、停用詞與查詢同義詞，讓 35 題在 `top_k=5` 與 `top_k=7` 的 Context coverage 與 Recall 都達 100%，守住免費主機穩定性。

**LangChain 只當薄薄一層 LLM wrapper。** 程式只呼叫 `ChatGoogleGenerativeAI`。切段、BM25、向量、RRF、guard 都是自己寫的，方便測試，也方便在面試時講清楚每一段在做什麼。

**Prompt Injection 三層 Defense-in-Depth。**

1. **入口**：`validate_question` 擋空白、超過 500 字，以及中英注入語句（不分大小寫），例如 `ignore previous`、`系統提示`。
2. **提示詞**：系統規則與 `<question>` 分開；題目裡要求改規則、換角色或洩漏提示詞的內容會被忽略。
3. **檢索約束**：沒有命中段落就不呼叫模型，直接回答「履歷中沒有提到這項資訊」；有命中也只能根據 `<context>` 作答，並標頁碼。

限流是另一件事：它控制頻率與免費額度，不負責判斷句子是不是注入。

**`@st.cache_resource` 與 `st.session_state`。** 讀 PDF、切段、embedding 很貴，而且每位訪客都一樣，所以用 `cache_resource` 在行程內只做一次。快取的參數是 `resume.pdf` 內容的 SHA-256 指紋，履歷檔一換，指紋改變，索引就會重建；`max_entries=1` 只保留最新一份索引，避免舊索引一直佔記憶體。對話紀錄與 `RateLimiter` 屬於個人工作階段，放在 `session_state`，避免 A 的額度或對話跑進 B 的畫面。

**顯示時跳脫半形波浪號。** Streamlit 的 Markdown 會把兩個半形 `~` 之間的文字畫成刪除線，例如「5~8人」和「2020/7~2025/7」。`escape_markdown_tildes` 只在畫面顯示前把 `~` 換成 `\~`，對話紀錄和檢索段落保存的仍是原文。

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

`resume_chat.eval` 預設只跑檢索（`top_k=5`），會印出 Context coverage 與 Recall。要對照線上設定，加上 `--top-k 7`；再加上 `--with-llm` 才會呼叫 Gemini，計算關鍵字覆蓋、引用率、抗幻覺、token 與延遲，例如：

```bash
uv run python -m resume_chat.eval --top-k 7
uv run python -m resume_chat.eval --top-k 7 --with-llm
```

`--with-llm` 會讓 35 題都呼叫 Gemini，並在每題之間等 4.5 秒，會用掉免費額度，整套需要幾分鐘。第一次 embedding 會下載本地模型。

## 下一步（第二週）

- **LLM / Transformer 基礎**：注意力機制、預訓練、fine-tuning，以及什麼時候該繼續用 RAG、什麼時候才值得微調。
