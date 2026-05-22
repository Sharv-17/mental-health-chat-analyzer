"""
emotion_detector.py
-------------------
Emotion detection AND sentiment analysis using two HuggingFace
pre-trained pipelines. No fine-tuning required — works out of the box.

Models used:
  • Sentiment : distilbert-base-uncased-finetuned-sst-2-english
  • Emotion   : j-hartmann/emotion-english-distilroberta-base
               (labels: anger, disgust, fear, joy, neutral, sadness, surprise)
"""

from transformers import pipeline as hf_pipeline
import streamlit as st

# ── Lazy-load pipelines (cached so they are only loaded once per session) ────

@st.cache_resource(show_spinner=False)
def get_sentiment_pipeline():
    """
    DistilBERT fine-tuned on SST-2.
    Returns POSITIVE / NEGATIVE + score.
    """
    return hf_pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        max_length=512,
    )


@st.cache_resource(show_spinner=False)
def get_emotion_pipeline():
    """
    DistilRoBERTa fine-tuned for 7-class emotion detection.
    Returns top emotion + all scores.
    """
    return hf_pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,          # return scores for ALL emotion labels
        truncation=True,
        max_length=512,
    )


# ── Public API ────────────────────────────────────────────────────────────────

EMOJI_MAP = {
    "anger":    "😠",
    "disgust":  "🤢",
    "fear":     "😨",
    "joy":      "😊",
    "neutral":  "😐",
    "sadness":  "😢",
    "surprise": "😮",
}


def analyze_sentiment(text: str) -> dict:
    """
    Returns:
        {
          "label":      "POSITIVE" | "NEGATIVE" | "NEUTRAL",
          "score":      0.97,
          "display":    "Positive 😊"
        }
    """
    pipe   = get_sentiment_pipeline()
    result = pipe(text[:512])[0]          # truncate just in case

    label  = result["label"]              # "POSITIVE" or "NEGATIVE"
    score  = round(result["score"], 4)

    # HuggingFace SST-2 doesn't return NEUTRAL — map low-confidence to neutral
    if score < 0.65:
        label = "NEUTRAL"

    emoji = {"POSITIVE": "😊", "NEGATIVE": "😔", "NEUTRAL": "😐"}.get(label, "")
    return {
        "label":   label,
        "score":   score,
        "display": f"{label.capitalize()} {emoji}",
    }


def analyze_emotions(text: str) -> dict:
    """
    Returns:
        {
          "top_emotion":  "sadness",
          "top_score":    0.82,
          "all_scores":   {"sadness": 0.82, "fear": 0.10, …},
          "display":      "Sadness 😢"
        }
    """
    pipe    = get_emotion_pipeline()
    results = pipe(text[:512])[0]         # list of {label, score} dicts

    all_scores  = {r["label"]: round(r["score"], 4) for r in results}
    top         = max(results, key=lambda r: r["score"])
    top_emotion = top["label"]
    top_score   = round(top["score"], 4)
    emoji       = EMOJI_MAP.get(top_emotion, "")

    return {
        "top_emotion": top_emotion,
        "top_score":   top_score,
        "all_scores":  all_scores,
        "display":     f"{top_emotion.capitalize()} {emoji}",
    }
