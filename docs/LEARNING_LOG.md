# 學習紀錄

## 目前進度
- 12/15–12/16 第 1 步「環境設定」完成：建好 uv 專案，第一版推上 GitHub

## 已學觀念
## 已學觀念
- uv：Python 的套件和環境管理工具，用 Rust 寫的，比 pip 快很多，還會用 uv.lock 鎖住版本，讓每台電腦的環境都一樣
- pyproject.toml 和 uv.lock 的差別：pyproject.toml 是專案需要的套件清單（dependencies），只寫版本範圍，可以手動改；uv.lock 由 uv 自動產生，鎖住所有套件的確切版本和校驗碼，不手動改。兩個都要 commit
- .venv 是什麼、為什麼不推上 GitHub：本機的虛擬環境，放實際裝好的套件。不推是因為檔案很大、只適用我這台 Intel Mac，而且別人跑 uv sync 就能重建
- .gitignore 的用途：列出不要上傳到 git 的檔案
- git amend：修改最近一次的 commit（訊息或作者都可以，我用它把作者 Email 換成 noreply）。只能用在還沒 push 的 commit，已經推出去的不要改
- GitHub noreply Email 和 fine-grained token：noreply 讓公開的 commit 不會露出我的真實 Email；fine-grained token 取代密碼來推送程式碼，只開放 resume-chat 一個 repo、只給 Contents 讀寫權限，就算外流影響也很小

## 下一步
- 讀文件，是寫程式把 `data/` 裡的履歷讀進來，變成程式可以處理的文字