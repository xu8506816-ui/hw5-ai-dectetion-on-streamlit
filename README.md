# AI 文本偵測 Demo (Streamlit)

一個極簡的 AI 生成文字傾向示範工具，以手刻的 n-gram 與風格特徵當作啟發式分數，在 Streamlit 介面上即時顯示 AI 風格機率。

## 功能
- 輸入任意段落，顯示 AI 風格機率 (%) 與進度條。
- 同時考量 AI/Human 常見 bigram 頻率與簡單的風格指標（平均字長、大小寫比例、數字比例）。
- 內建示範文字，方便快速試用。

## 環境需求
- Python 3.9+
- `streamlit`

## 安裝
```bash
pip install streamlit
# 若需隔離環境，建議先建立 venv/conda 再安裝
