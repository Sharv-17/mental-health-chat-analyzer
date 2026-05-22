"""
preprocess.py
-------------
All text cleaning and preprocessing functions used before feeding
text into the ML model. Steps: lowercase, remove punctuation,
remove stopwords, tokenize, lemmatize.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ── Download required NLTK data (runs once, cached after that) ──────────────
def download_nltk_data():
    packages = ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
                "punkt_tab", "omw-1.4"]
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

download_nltk_data()

# ── Initialise lemmatizer and stopwords once (expensive to reload) ──────────
lemmatizer = WordNetLemmatizer()
STOP_WORDS  = set(stopwords.words("english"))

# Keep negation words — they carry sentiment meaning
NEGATION_WORDS = {"no", "not", "nor", "never", "neither", "hardly",
                  "barely", "scarcely", "without", "nothing"}
STOP_WORDS -= NEGATION_WORDS   # do NOT remove negations


# ── Individual preprocessing steps ─────────────────────────────────────────

def to_lowercase(text: str) -> str:
    """Convert all characters to lowercase."""
    return text.lower()


def remove_urls(text: str) -> str:
    """Remove http/https URLs from text."""
    return re.sub(r"http\S+|www\S+", "", text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation and special characters, keeping spaces."""
    return re.sub(r"[^a-z\s]", " ", text)


def remove_extra_whitespace(text: str) -> str:
    """Collapse multiple spaces into one and strip edges."""
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list:
    """Split cleaned text into individual word tokens."""
    return word_tokenize(text)


def remove_stopwords(tokens: list) -> list:
    """Remove common English stopwords (negations kept)."""
    return [t for t in tokens if t not in STOP_WORDS]


def lemmatize(tokens: list) -> list:
    """Reduce each word to its root form (run/running → run)."""
    return [lemmatizer.lemmatize(t) for t in tokens]


# ── Master pipeline ─────────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    """
    Full preprocessing pipeline.
    Returns a single clean string ready for TF-IDF vectorization.
    """
    text = to_lowercase(text)
    text = remove_urls(text)
    text = remove_punctuation(text)
    text = remove_extra_whitespace(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)


def preprocess_batch(texts) -> list:
    """Apply the preprocessing pipeline to a list / pandas Series of texts."""
    return [preprocess(str(t)) for t in texts]
