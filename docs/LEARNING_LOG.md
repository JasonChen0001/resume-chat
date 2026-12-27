# 學習紀錄

## 目前進度

- 第 1 步到第 11 步都完成了（2026-12-18）。
- 網站已上線：[https://jason-chen-resume.streamlit.app](https://jason-chen-resume.streamlit.app)
- 最新評估（2026-12-27，35 題：29 題可回答 + 6 題陷阱，依段落切段）：線上設定 `top_k=7` 含 Gemini 生成，Context coverage@7 29/29（100.0%）、Recall@7 29/29（100.0%）、Keyword coverage 28/29（96.6%）、Citation 29/29（100.0%）、Anti-hallucination 6/6（100.0%）、總 token 142,772、平均延遲 2.30s。離線檢查：49 個測試通過；`top_k=5` 與 `top_k=7` 的 Context coverage 與 Recall 都是 29/29。這組 35 題沒有 `top_k=5` 的 Gemini 生成數字。
- 已知限制：Q32「Jason 在大聯大控股負責過哪些專案？」檢索段落已含第 3 頁第 6 項「團隊管理」，但生成答案只列第 1 到第 5 項。保留 Q32 原本的關鍵字，記為已知限制。
- 上線 `app.py` 用 `TOP_K = 7`，並提供中英文介面切換。
- 歷史評估（30 題、固定視窗切段，12/21–12/25）：基準 `top_k=5` 時 Recall@5 100.0%、關鍵字覆蓋 95.8%、抗幻覺 100%。
- 第二週 2-1 Transformer 轉換器與 Self-Attention 自注意力機制完成了（2026-12-24）。

## 第 1 步｜環境設定（12/15–12/16）

建好 uv 專案，第一版推上 GitHub。

- uv：Python 的套件和環境管理工具，用 Rust 寫的，比 pip 快很多，還會用 uv.lock 鎖住版本，讓每台電腦的環境都一樣。
- pyproject.toml 和 uv.lock 的差別：pyproject.toml 是專案需要的套件清單（dependencies），只寫版本範圍，可以手動改；uv.lock 由 uv 自動產生，鎖住所有套件的確切版本和校驗碼，不手動改。兩個都要 commit。
- .venv 是什麼、為什麼不推上 GitHub：本機的虛擬環境，放實際裝好的套件。不推是因為檔案很大、只適用我這台 Intel Mac，而且別人跑 uv sync 就能重建。
- .gitignore 的用途：列出不要上傳到 git 的檔案。
- git amend：修改最近一次的 commit（訊息或作者都可以，我用它把作者 Email 換成 noreply）。只能用在還沒 push 的 commit，已經推出去的不要改。
- GitHub noreply Email 和 fine-grained token：noreply 讓公開的 commit 不會露出我的真實 Email；fine-grained token 取代密碼來推送程式碼，只開放 resume-chat 一個 repo、只給 Contents 讀寫權限，就算外流影響也很小。

## 第 2 步｜目標與完成標準（12/16）

先寫 `docs/GOALS.md`，再寫程式。完成標準包括：25 題評估、hit rate@5 ≥ 90%、範圍外的問題 100% 說找不到、平均回應 < 5 秒、花費 NT$0、公開資料不含電話／Email／地址、API key 不進 repo。

## 第 3 步｜讀履歷（12/17）

`ingest.py` 用 pypdf 把每一頁抽成 `Page`（來源、頁碼、文字）。頁碼從 1 開始，之後回答才標得出「第幾頁」。放進 repo 的是拿掉電話、Email、詳細地址的公開版履歷。

## 第 4 步｜切段（12/17）

`chunk.py` 用固定視窗切段，預設 300 字、重疊 60 字。重疊是為了讓句子被切斷時，下一段還留得住前一段的結尾。段太短會沒有上下文，段太長會稀釋關鍵字、也比較吃 context window。空頁直接跳過。

## 第 5 步｜Embedding（12/17）

`embed.py` 用 fastembed 在本機跑 `paraphrase-multilingual-MiniLM-L12-v2`，把中英段落變成向量。語意相近的句子，向量方向會接近。模型下載一次就好，不算進 Gemini 的 token，也沒有 embedding API 費用。

## 第 6 步｜Cosine similarity（12/17）

`retrieve.py` 的向量搜尋比的是方向，不是向量長度：先算點積，再除以兩邊的長度。越接近 1 越像。取出分數最高的前 k 段。這一步還不會處理「OCPJP」這種必須字面命中的詞。

## 第 7 步｜BM25 與 Hybrid RRF（12/17）

jieba 先把句子切成詞，`bm25s` 做關鍵字檢索。BM25 強在專有名詞，弱在改寫（問「老闆」，履歷寫「創立」）。向量剛好相反。兩邊分數不能直接相加，所以 Reciprocal Rank Fusion 加的是名次：`1 / (k + rank)`，預設 k=60。

## 第 8 步｜生成、引用與幻覺（12/17）

`generate.py` 只用 LangChain 的 `ChatGoogleGenerativeAI` 呼叫 Gemini。系統提示規定：只能根據 `<context>` 回答、每個重點標頁碼、題目裡想改規則的指令要忽略。檢索是空的就不呼叫模型，直接回「履歷中沒有提到這項資訊」。回傳裡留下 input/output token 和延遲，之後才能談免費額度夠不夠。

## 第 9 步｜評估（12/18）

`eval/questions.json` 有 25 題：20 題對得到頁碼和關鍵字，5 題是陷阱（Rust、薪資、電話 Email、沒考過的雲端證照、Kubernetes）。指標分開看：Recall@k 是檢索有沒有帶到對的頁，keyword coverage 和 citation 看答案內容，anti-hallucination 看陷阱題有沒有老實說找不到。

## 第 10 步｜防護、介面與上線（12/18）

`guard.py` 擋空白、超過 500 字、中英 prompt injection（先 `lower()` 再比，所以大小寫沒差），並用滑動視窗限流。`app.py` 把索引放在 `@st.cache_resource`（大家共用、只算一次），把對話和限流器放在 `st.session_state`（每人一份）。部署在 Streamlit Community Cloud，生成走 Google AI Studio 免費額度，成本 NT$0。

## 第 11 步｜周邊打磨（12/18）

作品要給面試官看得懂，也要讓之後改程式時 CI 會擋。這一步補了：

- README：架構、`top_k` 3/5/10 的實測表、為什麼上線用 `TOP_K = 8`、三層注入防護。
- 單元測試：切段、guard、cosine、BM25、25 題考題檔。測試不打 Gemini。
- `pytest`、`mypy`、GitHub Actions（ruff、format、mypy、pytest）。
- 作者欄只留名字；`.env`、`.env.*`、`.streamlit/secrets.toml` 不進 git。

## 第二週調校｜30 題評估與零記憶體最佳化（12/21–12/22）

履歷改成 9 頁後，考題擴成 30 題（24 題可回答 + 6 題陷阱）。先用舊設定量一次：300/60、`top_k=5` 的 Recall@5 是 95.8%（23/24），關鍵字覆蓋掉到 70.8%（17/24）。把 `top_k` 拉到 8，Recall@8 到 100%，關鍵字仍只有 79.2%，引用率還掉到 91.7%。問題在切段太碎、專有名詞被 jieba 切開，以及「Jason」「嗎」這類詞佔掉 BM25。

沒有先上 Cross-Encoder Reranker。多語模型本身要約 0.6–1.1 GB RAM，Streamlit Community Cloud 免費方案大約 1 GB，容易 OOM。改走零額外記憶體：jieba 自訂詞典（大聯大、重訓、OCPJP 等）、停用詞，以及 300/60、500/100、600/120 的切段 A/B。500/100 的 Recall 最好。

生成端補了 `_extract_cited_pages`，從 `[第 X 頁]` 與 `[Page X]` 抽出不重複、已排序的頁碼；拒絕回答時不帶頁碼。評估端用 `_normalize` 去掉空白與換行再轉小寫，關鍵字比對比較穩。`app.py` 加上中英文介面切換，上線 `TOP_K = 7`，避免中英自傳重複段落佔滿前幾名。

最終實測（v2、500/100、`top_k=5` + 自訂詞典/停用詞）：Recall@5 100.0%、Keyword coverage 95.8%、Anti-hallucination 100.0%、平均延遲 4.80s、成本 NT$0。

## 第二週 2-1｜Transformer 轉換器與 Self-Attention 自注意力機制（12/24）

這一步把 Transformer 轉換器裡的 Self-Attention 自注意力機制講清楚，也把它跟這個履歷問答 RAG 的檢索分開。

- Self-Attention 自注意力機制：每個 token 會做出三個向量：Query 查詢、Key 鍵、Value 值。這個 token 的 Query 跟所有 token 的 Key 做點積，再除以 sqrt(d_k)，接著用 Softmax 歸一化，把分數變成加總為 100% 的權重。新的向量是這些 Value 的加權和，所以這個 token 會吸收上下文。這是軟性分布，不是只留分數最高的那一個。問「Jason 有哪些 AI 專案？」時，「專案」可以同時注意「AI」和「Jason」。
- 加權和之後的新向量就是結果，不會拿這個新向量再去搜履歷。
- RAG 檢索增強生成先在模型外面找出相關履歷段落（向量檢索加 BM25，再用 RRF 融合名次），把這些段落和問題一起放進 prompt。Self-Attention 接著在這個 prompt 裡面把詞跟詞連起來。
- 向量檢索和 Self-Attention 的共同點：都是拿一個「我在找什麼」的向量，去跟候選向量比較，分數比較高的就用得比較多。差別是：向量檢索是在文件段落之間做選擇；Self-Attention 是在 prompt 裡面把詞連起來。
- 計算量大約是 O(n^2)。輸入長度 n 變成兩倍，兩兩注意力比較大約變成 4 倍。從 1,000 個 token 到 3,000 個 token，長度是 3 倍，比較次數大約是 9 倍。所以 RAG 會先檢索，只把相關段落和問題放進 prompt。

## 第二週調校｜8 頁履歷更新、同義詞與 @7 驗證（12/24–12/25）

履歷精簡為 8 頁後，同步更新 `eval/questions.json` 的預期頁碼與關鍵字（例如 Q13 補 `Appium`、Q18 預期頁碼 `[5, 6]`、Q26 對齊作品指標）。實測過程解掉三個具體問題：

- **查詢同義詞（`retrieve.py`）**：問「證照」時，TQC 段落原文寫的是「資格認證」，BM25 原本對不到。在 `CUSTOM_TERMS` 加入 `"資格認證"`，並加上小規模 `QUERY_SYNONYMS` 與 `expand_query_tokens`，只在查詢端展開同義詞，不改履歷原文、不增記憶體。
- **評分對照表與 CLI 參數（`eval.py`）**：Q4 原文寫「創立」，模型常答「創辦人」；加入 `KEYWORD_ALIASES` 與 `_keyword_hit` 處理語意等價，同時用 `argparse` 加上 `--top-k`（預設 5），保留 `@5` 基準又能實測線上 `@7`。
- **頁碼歸屬與第三人稱提示詞（`generate.py`）**：規則 5 明確要求跨頁證照標註事實本身所在頁；規則 6 與角色定義明確要求一律以第三人稱稱呼 Jason，避免把自傳裡的「我」照抄成「是我」。

實測結果（8 頁履歷、30 題）：`top_k=5` 達 Recall@5 100%、Keyword coverage 95.8%、Citation 100%、Anti-hallucination 100%；線上設定 `top_k=7` 達四項皆 100%（24/24、6/6）、平均延遲 1.36s；離線單元測試擴充至 35 個全過。

## 第二週調校｜修正檢索缺漏：段落切段、相鄰段與 35 題評估（12/26–12/27）

這一輪處理摘要、列舉類問題漏項的情況，例如「請摘要介紹 Jason 的工作經歷與核心強項？」「Jason 在大聯大控股負責過哪些專案？」「Jason 有哪些 AI 專案或實作經驗？」。考題從 30 題擴成 35 題（29 題可回答 + 6 題陷阱），新增 Q31–Q35。

- **依段落切段（`chunk.py`）**：從固定視窗 500/100 改成先依段落標題（`DEFAULT_SECTION_HEADINGS`）和標籤結尾行切開。段落不超過 1250 字（`DEFAULT_CHUNK_SIZE`）就整段保留；超過才切開，重疊 200 字（`DEFAULT_OVERLAP`），尾巴短於 200 字（`DEFAULT_MIN_TAIL_SIZE`）就併回前一段。`Chunk` 新增 `section` 欄位記錄所屬段落標題，段落標題會跨頁延續，換文件時重設。8 頁履歷目前切成 22 段。
- **相鄰段補齊（`retrieve.py`）**：RRF 取前 `top_k` 段後，補上前後各 1 段（`NEIGHBOR_WINDOW = 1`），只補同一份文件、同一段落標題的段；命中段短於 50 字（`SHORT_CHUNK_CHARS = 50`）時也允許補前後段。`QUERY_SYNONYMS` 新增「技能」→「專長」「擅長」、「專案」→「作品」。
- **提示詞（`generate.py`）**：新增規則 7，摘要、列舉或「有哪些」問題要整合 context 中所有相關段落，原文有編號清單時從第一項列到最後一項，不自行省略；新增規則 8，問題問得比履歷更細時，先說明履歷沒有該細節，再補充履歷實際記載的內容。`_extract_cited_pages` 改成能讀出同一個括號裡的多個頁碼，例如 `[第 3 頁, 第 7 頁]`。
- **評估（`eval.py`）**：新增 Context coverage，檢查檢索回來的段落文字是否包含該題所有指定關鍵字，用來分辨「沒檢索到」和「檢索到了但模型沒寫」。`KW_MISS` 會列出缺少的關鍵字和完整答案。`_normalize` 把全形「～」和數字之間的「至」「到」「-」統一成「~」；`KEYWORD_ALIASES` 新增「5~8人」→「管理6人」。
- **介面（`app.py`）**：`escape_markdown_tildes` 在顯示前跳脫半形 `~`，避免「5~8人」被畫成刪除線。索引快取改用 `resume.pdf` 的 SHA-256 指紋當參數，履歷換了就重建索引，`max_entries=1` 只留最新一份。
- **測試**：新增 `tests/test_app.py`、`tests/test_context_coverage.py`，並擴充切段、檢索與評估測試；`test_context_coverage.py` 會在 `top_k=5` 和 `top_k=7` 檢查所有可回答題的檢索內容覆蓋率。離線測試共 49 個，全部通過。

實測結果（2026-12-27，35 題）：

- 離線檢索：`top_k=5` 與 `top_k=7` 的 Context coverage 與 Recall 都是 29/29（100.0%）。
- 線上設定 `top_k=7` 含 Gemini：Context coverage@7 29/29（100.0%）、Recall@7 29/29（100.0%）、Keyword coverage 28/29（96.6%）、Citation 29/29（100.0%）、Anti-hallucination 6/6（100.0%）、總 token 142,772、平均延遲 2.30s。
- 這組 35 題沒有跑 `top_k=5` 的 Gemini 生成評估。

**已知限制（Q32）。** Q32 的檢索段落已包含第 3 頁第 6 項「團隊管理」，但生成答案只列出第 1 到第 5 項，漏掉「團隊管理」。決定保留 Q32 原本的關鍵字，不為了分數改考題，並記為已知限制。直接問「Jason會團隊管理嗎」時，本機回答正確列出漫豚豚冰坊與大聯大的團隊管理經驗。

本機手動測試也通過：摘要介紹、AI 專案、創業心得、技術與工具。兩個小地方先記下、不另外改程式：AI 專案的回答把第 5 頁整體專長裡的 Grok Bot、RAG、LangChain 也列進履歷問答作品的工具；創業心得的回答少了「創業讓我真正承擔營運成敗」。

## 下一步（第二週，12/22–12/28）

- 2-2 預訓練（pretraining）和 fine-tuning 微調的差別。
- RAG 跟微調的取捨：什麼時候該繼續用 RAG、什麼時候才值得微調。
