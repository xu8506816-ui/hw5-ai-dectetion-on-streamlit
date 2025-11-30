import math
from collections import Counter
import streamlit as st

# Simple word-level n-gram frequency model (tiny hand-crafted priors)
AI_BIGRAMS = {
    ("in", "this"): 3, ("this", "paper"): 3, ("results", "show"): 3,
    ("as", "well"): 2, ("moreover", "the"): 2, ("in", "order"): 2,
    ("the", "model"): 3, ("we", "present"): 3, ("our", "method"): 3,
}
HUMAN_BIGRAMS = {
    ("i", "think"): 3, ("kind", "of"): 3, ("you", "know"): 3,
    ("when", "i"): 2, ("i", "was"): 2, ("sort", "of"): 2,
    ("it", "was"): 2, ("i", "mean"): 2, ("at", "least"): 2,
}

def tokenize(text: str):
    return [w.strip(".,;:!?()[]\"'").lower() for w in text.split() if w.strip()]

def bigram_score(tokens, model):
    if len(tokens) < 2:
        return 0.0
    bigrams = list(zip(tokens, tokens[1:]))
    counts = Counter(bigrams)
    score = 0.0
    for bg, c in counts.items():
        score += c * model.get(bg, 0)
    return score / max(len(bigrams), 1)

def stylistic_features(text, tokens):
    avg_len = sum(len(t) for t in tokens) / max(len(tokens), 1)
    caps_ratio = sum(1 for ch in text if ch.isupper()) / max(len(text), 1)
    digit_ratio = sum(1 for ch in text if ch.isdigit()) / max(len(text), 1)
    return avg_len, caps_ratio, digit_ratio

def predict_ai_probability(text):
    tokens = tokenize(text)
    ai_bi = bigram_score(tokens, AI_BIGRAMS)
    human_bi = bigram_score(tokens, HUMAN_BIGRAMS)

    avg_len, caps_ratio, digit_ratio = stylistic_features(text, tokens)

    # Weighted heuristic combining signals
    # Bigger ai_bi vs human_bi pushes toward AI; longer avg_len mildly pushes to AI
    raw = (
        0.6 * (ai_bi - human_bi) +
        0.3 * (avg_len - 4) / 6 +  # >4 chars/word leans AI-ish academic
        0.1 * (0.02 - caps_ratio) +  # heavy caps usually human emphasis
        -0.05 * digit_ratio          # many digits can be human (lists, years)
    )
    prob = 1 / (1 + math.exp(-raw))
    return max(0.0, min(1.0, prob))

st.set_page_config(page_title="AI 文字辨識器", page_icon="🕵️", layout="wide")

st.title("AI 文字辨識器 🕵️")
st.write("輸入一段文章，顯示越接近 100% 代表越像 AI 產生。")

sample = (
    "In this paper, we present a method to improve results. "
    "Moreover, the model achieves strong performance in experiments."
)
text = st.text_area("貼上文字", value=sample, height=220)

if st.button("分析"):
    if not text.strip():
        st.warning("請輸入文字")
    else:
        prob = predict_ai_probability(text)
        pct = round(prob * 100, 1)
        st.metric("AI 生成機率", f"{pct}%")
        st.progress(prob, text="AI 風格程度")

        st.subheader("提示")
        st.write(
            "- 此為簡化模型，僅供示範；真實偵測需更大語料與模型校正。\n"
            "- 若想提高準確度，可收集 AI 與人類文本，擴充 n-gram 與特徵，"
            "再用邏輯迴歸或輕量分類器訓練。"
        )
