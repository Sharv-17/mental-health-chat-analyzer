"""
app.py
------
Main Streamlit web application for the Mental Health Chat Analyzer.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from datetime import datetime

# ── Local modules ─────────────────────────────────────────────────────────────
from model           import load_model, predict, train_model, DATASET_PATH
from emotion_detector import analyze_sentiment, analyze_emotions
from coping_tips     import get_tips

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be the FIRST streamlit call)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Mental Health Chat Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #e8e6f0;
}

/* ── Main container ── */
section.main > div { max-width: 1100px; margin: auto; }

/* ── Hero header ── */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    background: linear-gradient(90deg, #a78bfa, #f472b6, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #a0a0c0;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}

/* ── Result cards ── */
.result-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}
.result-card h4 {
    color: #a78bfa;
    margin: 0 0 0.4rem 0;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.result-card .value {
    font-size: 1.4rem;
    font-weight: 600;
    color: #f0eeff;
}

/* ── Badge colours ── */
.badge-depression { color: #f87171; }
.badge-anxiety    { color: #fbbf24; }
.badge-stress     { color: #fb923c; }
.badge-normal     { color: #4ade80; }
.badge-positive   { color: #4ade80; }
.badge-negative   { color: #f87171; }
.badge-neutral    { color: #94a3b8; }

/* ── Tip items ── */
.tip-item {
    background: rgba(167,139,250,0.08);
    border-left: 3px solid #a78bfa;
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.92rem;
}

/* ── Hotline box ── */
.hotline-box {
    background: rgba(248,113,113,0.12);
    border: 1px solid rgba(248,113,113,0.3);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-top: 1rem;
    font-size: 0.9rem;
}

/* ── History table ── */
.history-row {
    background: rgba(255,255,255,0.04);
    border-radius: 8px;
    padding: 0.5rem 0.8rem;
    margin-bottom: 0.4rem;
    font-size: 0.85rem;
    display: flex;
    gap: 1rem;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(15,12,41,0.8);
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] .stButton>button {
    width: 100%;
}

/* ── Primary button ── */
.stButton>button {
    background: linear-gradient(135deg, #7c3aed, #db2777);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    font-weight: 600;
    font-size: 1rem;
    transition: opacity 0.2s;
}
.stButton>button:hover { opacity: 0.85; }

/* ── Text area ── */
.stTextArea textarea {
    background: rgba(255,255,255,0.06) !important;
    color: #e8e6f0 !important;
    border: 1px solid rgba(167,139,250,0.3) !important;
    border-radius: 12px !important;
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.08); }

/* ── Section headers ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #c4b5fd;
    margin-bottom: 0.7rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ── Confidence bar ── */
.conf-bar-bg {
    background: rgba(255,255,255,0.1);
    border-radius: 999px;
    height: 10px;
    margin-top: 0.4rem;
}
.conf-bar-fill {
    height: 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, #7c3aed, #db2777);
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE  (persists across reruns within one session)
# ══════════════════════════════════════════════════════════════════════════════
if "history"    not in st.session_state: st.session_state.history    = []
if "ml_model"   not in st.session_state: st.session_state.ml_model   = None
if "last_result" not in st.session_state: st.session_state.last_result = None


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

LABEL_COLOUR = {
    "depression": "#f87171",
    "anxiety":    "#fbbf24",
    "stress":     "#fb923c",
    "normal":     "#4ade80",
}
LABEL_EMOJI  = {
    "depression": "💔", "anxiety": "⚡",
    "stress":     "🔥", "normal":  "✅",
}
EMOTION_COLOURS = {
    "anger":    "#ef4444", "disgust": "#84cc16",
    "fear":     "#a78bfa", "joy":     "#fbbf24",
    "neutral":  "#94a3b8", "sadness": "#60a5fa",
    "surprise": "#f472b6",
}


def make_emotion_chart(all_scores: dict) -> plt.Figure:
    """Create a horizontal bar chart for emotion scores."""
    emotions = list(all_scores.keys())
    scores   = [all_scores[e] * 100 for e in emotions]
    colours  = [EMOTION_COLOURS.get(e, "#a78bfa") for e in emotions]

    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")

    bars = ax.barh(emotions, scores, color=colours, height=0.55, edgecolor="none")

    # Value labels
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{score:.1f}%", va="center", ha="left",
                color="#e8e6f0", fontsize=9)

    ax.set_xlim(0, 115)
    ax.set_xlabel("Score (%)", color="#a0a0c0", fontsize=9)
    ax.tick_params(colors="#e8e6f0", labelsize=10)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.xaxis.set_visible(False)
    plt.tight_layout(pad=0.5)
    return fig


def make_prob_chart(all_probs: dict) -> plt.Figure:
    """Donut chart of all class probabilities."""
    labels  = list(all_probs.keys())
    values  = [all_probs[l] * 100 for l in labels]
    colours = [LABEL_COLOUR.get(l, "#a78bfa") for l in labels]

    fig, ax = plt.subplots(figsize=(4, 3))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")

    wedges, texts, autotexts = ax.pie(
        values, labels=labels, colors=colours,
        autopct="%1.0f%%", startangle=140,
        wedgeprops=dict(width=0.5, edgecolor="none"),
        textprops=dict(color="#e8e6f0", fontsize=9),
    )
    for at in autotexts:
        at.set_color("#e8e6f0")
        at.set_fontsize(8)

    ax.set_title("Class Probabilities", color="#c4b5fd", fontsize=10, pad=8)
    plt.tight_layout(pad=0)
    return fig


def get_model():
    """Load ML model once and cache in session state."""
    if st.session_state.ml_model is None:
        with st.spinner("Loading ML model …"):
            st.session_state.ml_model = load_model()
    return st.session_state.ml_model


def run_analysis(text: str) -> dict:
    """Run all three analyses and combine results."""
    pipeline  = get_model()
    ml_result = predict(text, pipeline)
    sentiment = analyze_sentiment(text)
    emotions  = analyze_emotions(text)
    tips_data = get_tips(ml_result["label"])

    result = {
        "text":       text,
        "timestamp":  datetime.now().strftime("%H:%M:%S"),
        "ml":         ml_result,
        "sentiment":  sentiment,
        "emotions":   emotions,
        "tips":       tips_data,
    }
    # Push to history (keep last 10)
    st.session_state.history.insert(0, {
        "time":      result["timestamp"],
        "snippet":   text[:60] + ("…" if len(text) > 60 else ""),
        "condition": ml_result["label"],
        "sentiment": sentiment["label"],
        "emotion":   emotions["top_emotion"],
    })
    st.session_state.history = st.session_state.history[:10]
    st.session_state.last_result = result
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧠 Mental Health\nChat Analyzer")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🔍 Analyze", "📜 History", "📊 Model Info"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "This tool uses two NLP models:\n"
        "- **TF-IDF + Logistic Regression** (custom, trained on mental health dataset)\n"
        "- **DistilBERT** (HuggingFace pre-trained, for sentiment & emotion)\n\n"
        "_This is NOT a substitute for professional help._"
    )

    st.markdown("---")
    if st.button("🔄 Retrain ML Model"):
        with st.spinner("Retraining …"):
            result = train_model(DATASET_PATH)
            st.session_state.ml_model = result["pipeline"]
        st.success(f"Retrained! Accuracy: {result['accuracy']:.2%}")

    if st.session_state.history:
        csv_data = pd.DataFrame(st.session_state.history).to_csv(index=False)
        st.download_button(
            "📥 Export History CSV",
            data=csv_data,
            file_name="mhca_history.csv",
            mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: ANALYZE
# ══════════════════════════════════════════════════════════════════════════════
if page == "🔍 Analyze":

    st.markdown('<div class="hero-title">🧠 Mental Health Chat Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Type how you\'re feeling — get instant, compassionate analysis.</div>', unsafe_allow_html=True)

    # ── Input ──────────────────────────────────────────────────────────────────
    user_text = st.text_area(
        "Your message",
        placeholder="Write how you've been feeling lately… (e.g. 'I can't stop worrying about everything and I feel exhausted all the time')",
        height=130,
        label_visibility="collapsed",
    )

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        analyze_clicked = st.button("🔍 Analyze", use_container_width=True)
    with col_clear:
        clear_clicked = st.button("✖ Clear", use_container_width=False)

    if clear_clicked:
        st.session_state.last_result = None
        st.rerun()

    # ── Run analysis ───────────────────────────────────────────────────────────
    if analyze_clicked:
        if not user_text.strip():
            st.warning("Please enter some text before clicking Analyze.")
        elif len(user_text.split()) < 3:
            st.warning("Please enter at least a few words for accurate analysis.")
        else:
            with st.spinner("Analyzing your message …"):
                result = run_analysis(user_text)

    # ── Display results ────────────────────────────────────────────────────────
    result = st.session_state.last_result
    if result:
        st.markdown("---")
        st.markdown('<div class="section-header">📊 Analysis Results</div>', unsafe_allow_html=True)

        # ── Row 1: three metric cards ──────────────────────────────────────────
        c1, c2, c3 = st.columns(3)

        with c1:
            lbl   = result["ml"]["label"]
            conf  = result["ml"]["confidence"]
            col   = LABEL_COLOUR.get(lbl, "#a78bfa")
            emoji = LABEL_EMOJI.get(lbl, "")
            pct   = int(conf * 100)
            st.markdown(f"""
            <div class="result-card">
                <h4>Mental Health Status</h4>
                <div class="value" style="color:{col}">{emoji} {lbl.capitalize()}</div>
                <div style="color:#a0a0c0; font-size:0.85rem; margin-top:0.3rem;">
                    Confidence: {pct}%
                </div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill" style="width:{pct}%; background:{col}99;"></div>
                </div>
            </div>""", unsafe_allow_html=True)

        with c2:
            s     = result["sentiment"]
            s_col = {"POSITIVE":"#4ade80","NEGATIVE":"#f87171","NEUTRAL":"#94a3b8"}.get(s["label"],"#e8e6f0")
            st.markdown(f"""
            <div class="result-card">
                <h4>Sentiment</h4>
                <div class="value" style="color:{s_col}">{s["display"]}</div>
                <div style="color:#a0a0c0; font-size:0.85rem; margin-top:0.3rem;">
                    Score: {s["score"]:.0%}
                </div>
            </div>""", unsafe_allow_html=True)

        with c3:
            e     = result["emotions"]
            e_col = EMOTION_COLOURS.get(e["top_emotion"], "#a78bfa")
            st.markdown(f"""
            <div class="result-card">
                <h4>Dominant Emotion</h4>
                <div class="value" style="color:{e_col}">{e["display"]}</div>
                <div style="color:#a0a0c0; font-size:0.85rem; margin-top:0.3rem;">
                    Score: {e["top_score"]:.0%}
                </div>
            </div>""", unsafe_allow_html=True)

        # ── Row 2: charts ──────────────────────────────────────────────────────
        st.markdown("---")
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.markdown('<div class="section-header">😊 Emotion Breakdown</div>', unsafe_allow_html=True)
            fig = make_emotion_chart(result["emotions"]["all_scores"])
            st.pyplot(fig, use_container_width=True)

        with col_right:
            st.markdown('<div class="section-header">🎯 Class Probabilities</div>', unsafe_allow_html=True)
            fig2 = make_prob_chart(result["ml"]["all_probs"])
            st.pyplot(fig2, use_container_width=True)

        # ── Row 3: coping tips ─────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">💡 Coping Tips</div>', unsafe_allow_html=True)

        tips_data = result["tips"]
        for tip in tips_data["tips"]:
            st.markdown(f'<div class="tip-item">{tip}</div>', unsafe_allow_html=True)

        if tips_data["hotline"]:
            st.markdown(
                f'<div class="hotline-box">📞 <strong>Crisis Support Lines</strong><br>{tips_data["hotline"]}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<p style="color:#666; font-size:0.78rem; margin-top:1.5rem;">'
            '⚠️ This tool is for informational purposes only and is not a substitute '
            'for professional mental health advice, diagnosis, or treatment.</p>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: HISTORY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📜 History":
    st.markdown('<div class="hero-title">📜 Session History</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Last 10 analyzed messages this session.</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("No messages analyzed yet. Go to the Analyze page to get started.")
    else:
        df = pd.DataFrame(st.session_state.history)
        df.columns = ["Time", "Message Snippet", "Condition", "Sentiment", "Top Emotion"]

        # Colour-code the condition column
        def colour_condition(val):
            colour = LABEL_COLOUR.get(val.lower(), "#e8e6f0")
            return f"color: {colour}; font-weight: 600"

        styled = df.style.applymap(colour_condition, subset=["Condition"])
        st.dataframe(styled, use_container_width=True, hide_index=True)

        # ── Simple bar chart of condition distribution ──────────────────────────
        if len(st.session_state.history) > 1:
            st.markdown("---")
            st.markdown("**Condition Distribution (this session)**")
            counts = df["Condition"].value_counts()
            colours = [LABEL_COLOUR.get(l.lower(), "#a78bfa") for l in counts.index]

            fig, ax = plt.subplots(figsize=(6, 2.5))
            fig.patch.set_facecolor("none")
            ax.set_facecolor("none")
            ax.bar(counts.index, counts.values, color=colours, edgecolor="none")
            ax.tick_params(colors="#e8e6f0")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.yaxis.set_visible(False)
            for i, v in enumerate(counts.values):
                ax.text(i, v + 0.05, str(v), ha="center", color="#e8e6f0", fontsize=11, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: MODEL INFO
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Info":
    st.markdown('<div class="hero-title">📊 Model Information</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Details about the models powering this application.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🤖 Model 1 — Custom ML")
        st.markdown("""
        | Property | Value |
        |---|---|
        | **Type** | TF-IDF + Logistic Regression |
        | **Vectoriser** | TF-IDF (5000 features, bigrams) |
        | **Task** | Mental Health Classification |
        | **Classes** | Normal, Stress, Anxiety, Depression |
        | **Training** | Trained on included dataset |
        """)

    with col2:
        st.markdown("### 🤗 Model 2 — Transformers (HuggingFace)")
        st.markdown("""
        | Property | Value |
        |---|---|
        | **Sentiment** | DistilBERT (SST-2) |
        | **Emotion** | DistilRoBERTa (7 emotions) |
        | **Fine-tuning** | None — pre-trained pipelines |
        | **Emotions** | Anger, Disgust, Fear, Joy, Neutral, Sadness, Surprise |
        """)

    st.markdown("---")
    st.markdown("### 🗂️ Dataset")
    try:
        import pandas as pd
        df = pd.read_csv(DATASET_PATH)
        st.markdown(f"**Rows:** {len(df)}  |  **Columns:** {list(df.columns)}")
        counts = df["label"].value_counts()

        fig, ax = plt.subplots(figsize=(5, 2.5))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("none")
        colours = [LABEL_COLOUR.get(l, "#a78bfa") for l in counts.index]
        ax.bar(counts.index, counts.values, color=colours, edgecolor="none")
        ax.tick_params(colors="#e8e6f0")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.yaxis.set_visible(False)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 0.1, str(v), ha="center", color="#e8e6f0", fontsize=11, fontweight="bold")
        ax.set_title("Label Distribution in Dataset", color="#c4b5fd")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

        with st.expander("Preview first 10 rows"):
            st.dataframe(df.head(10), use_container_width=True)
    except Exception as e:
        st.error(f"Could not load dataset: {e}")

    st.markdown("---")
    st.markdown("### 🔄 Preprocessing Pipeline")
    steps = [
        ("1️⃣ Lowercase", "Convert all text to lowercase"),
        ("2️⃣ Remove URLs", "Strip http/https links"),
        ("3️⃣ Remove Punctuation", "Keep only letters and spaces"),
        ("4️⃣ Remove Stopwords", "Drop common words (keeping negations like 'not', 'never')"),
        ("5️⃣ Tokenise", "Split text into individual words"),
        ("6️⃣ Lemmatise", "Reduce words to their root form (running → run)"),
    ]
    cols = st.columns(3)
    for i, (title, desc) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="result-card">
                <h4 style="font-size:0.9rem; color:#a78bfa">{title}</h4>
                <div style="font-size:0.85rem; color:#d0cce8">{desc}</div>
            </div>""", unsafe_allow_html=True)
