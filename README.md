# 🧠 Mental Health Chat Analyzer

A complete end-to-end NLP project that analyzes user text messages and detects **Stress**, **Anxiety**, **Depression**, and **Normal** mental health states — with emotion breakdown, sentiment analysis, and personalized coping tips.

---

## 📁 Project Structure

```
mental_health_analyzer/
│
├── app.py                    ← Streamlit web app (main entry point)
├── model.py                  ← TF-IDF + Logistic Regression training & prediction
├── preprocess.py             ← Text cleaning pipeline (lowercase → lemmatize)
├── emotion_detector.py       ← HuggingFace DistilBERT sentiment & emotion models
├── coping_tips.py            ← Evidence-based tips per detected condition
│
├── dataset/
│   └── mental_health.csv     ← 100-row labeled sample dataset (included)
│
├── saved_model/
│   └── tfidf_lr_model.pkl    ← Auto-generated on first run
│
├── requirements.txt          ← All Python dependencies
└── README.md                 ← This file
```

---

## ⚙️ Setup Instructions

### Step 1 — Clone / Download
```bash
# If using git:
git clone <your-repo-url>
cd mental_health_analyzer

# Or just unzip the project folder and cd into it
```

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv

# Activate (Windows):
venv\Scripts\activate

# Activate (Mac/Linux):
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```
> ⏳ First install takes ~5 minutes (downloading PyTorch + Transformers models).

### Step 4 — Run the app
```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 🚀 First Run Behaviour

When you first run the app and click **Analyze**:

1. **ML Model trains automatically** on `dataset/mental_health.csv` (takes ~5 seconds)
2. **HuggingFace models download** from the internet the first time (~300 MB total, cached after that)
3. All models are cached in memory for the rest of the session

---

## 🖥️ App Pages

| Page | Description |
|---|---|
| 🔍 **Analyze** | Main analysis — type your message and get results |
| 📜 **History** | Last 10 analyzed messages this session |
| 📊 **Model Info** | Dataset stats, model details, preprocessing pipeline |

---

## 🧠 How It Works

### Model 1 — Custom ML (TF-IDF + Logistic Regression)
- Preprocesses text (lowercase → remove stopwords → lemmatize)
- Converts to TF-IDF vectors (5000 features, unigrams + bigrams)
- Logistic Regression predicts: **Normal / Stress / Anxiety / Depression**
- Returns confidence score for each class

### Model 2 — HuggingFace Transformers (Pre-trained, no fine-tuning)
- **Sentiment**: `distilbert-base-uncased-finetuned-sst-2-english` → Positive / Negative / Neutral
- **Emotion**: `j-hartmann/emotion-english-distilroberta-base` → 7 emotions (anger, fear, joy, sadness, etc.)

---

## 📊 Output

For each message you analyze, the app shows:
- **Mental health classification** + confidence bar
- **Sentiment** (Positive / Negative / Neutral)
- **Dominant emotion** from 7 emotion classes
- **Emotion breakdown chart** (horizontal bar)
- **Class probability donut chart**
- **Personalized coping tips** (5–7 tips based on detected condition)
- **Crisis helpline numbers** (for stress/anxiety/depression)

---

## 🗄️ Dataset

The included `dataset/mental_health.csv` has 100 hand-crafted rows with:

| Column | Description |
|---|---|
| `text` | A user message (1–3 sentences) |
| `label` | One of: `normal`, `stress`, `anxiety`, `depression` |

You can replace this with a larger public dataset from Kaggle (e.g., search "mental health Reddit dataset") — just ensure it has the same two columns.

---

## 🔧 Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| HuggingFace model download fails | Check internet connection; models are ~300 MB |
| `NLTK data not found` | The app downloads NLTK data automatically; ensure internet is available |
| Low model accuracy | Click **Retrain ML Model** in the sidebar or add more data to the dataset |
| Streamlit port busy | Run `streamlit run app.py --server.port 8502` |

---

## ⚠️ Disclaimer

This application is built for **educational purposes** (college mini project).  
It is **NOT** a substitute for professional mental health advice, diagnosis, or treatment.  
If you or someone you know is struggling, please reach out to a qualified mental health professional.

**India Crisis Helplines:**
- iCall: 9152987821
- Vandrevala Foundation: 1860-2662-345 (24/7)
- NIMHANS: 080-46110007

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Streamlit** — Web UI
- **scikit-learn** — TF-IDF + Logistic Regression
- **HuggingFace Transformers** — DistilBERT, DistilRoBERTa
- **NLTK** — Preprocessing (stopwords, lemmatization)
- **Matplotlib** — Charts and visualizations
- **Pandas / NumPy** — Data handling

---

*Built as a college mini project demonstrating classical ML + transformer-based NLP.*
