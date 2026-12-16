# 專案目標：履歷問答 RAG
使用者用自然語言詢問 Jason 的經歷，系統從履歷與作品文件中找出相關段落，附上出處回答。

## 1. 成果
- **公開 GitHub repo**：程式碼、測試、評估考題集與 CI 都在 repo 裡。
- **完整可用的 Streamlit 網頁**：有公開網址，任何人都能提問；混合檢索（BM25 + 向量 + 重新排序）、每個回答附出處、找不到就說找不到、輸入檢查防 prompt injection、使用次數限制。
- **README**：說明架構、設計取捨、評估數字與執行方式。

## 2. 完成標準
- 評估考題集 25 題（問題 + 正確出處），每次改動都在 CI 自動重跑
- 檢索命中率 hit rate@5 ≥ 90%
- 回答忠實度 ≥ 90%
- 範圍外的問題 100% 回答「找不到」
- 平均回應時間 < 5 秒
- 花費 NT$0（只用免費額度）
- 公開資料不含電話、Email、地址
- API key 不進 repo（只放環境變數或 Streamlit secrets）

## 3. 必須講得出的觀念
**第一週**
- token、context window
- embedding、cosine similarity
- 切段（chunking）的取捨
- BM25 與向量檢索的差異、rerank
- prompt 設計、幻覺（hallucination）
- 評估指標（命中率、忠實度）
- prompt injection 與防護
**第二週**
- Transformer、注意力機制（attention）
- 預訓練（pretraining）、微調（fine-tuning）
- RAG 與 fine-tuning 的差異與取捨

## 4. 時程
- **第一週（12/15–12/21）**：做出可上線的完整作品。
- **第二週（12/22–12/28）**：深入 Transformer、注意力、預訓練與 fine-tuning；用評估數字調校作品。
- 進度提前就把時程往前移。

## 5. 修改紀錄
- 2026-12-15：建立。