<!-- BADGES -->
![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-red)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

# 🛡️ Indonesian Social-Media Negative Comment Filter

Final project for **Artificial Intelligence (CIK4104)** — Topic #13.
An end-to-end system for **filtering negative comments** on social media, with
special handling for the two hardest *edge cases*: **sarcasm** and **slang**.

> Project doctrine: *"A model with 99% accuracy is worthless if end users
> can't interact with it."* — which is why this system is
> **live, has a REST API, and is robust against bad input**, not just a
> notebook.

## 🎯 Problem (Measurable Goal)

Manual comment moderation doesn't scale. Ordinary classification models **fail
on sarcasm** — sentences that are literally positive but mean something
negative (*"bagus banget, baru 5 menit rusak"*) — and **fail on slang**
(*"gblk", "bgt"*).

**Measurable goal:**
- Filter negative comments with **F1-Score ≥ 0.85** (achieved: **0.879**).
- **Beat the majority-class baseline** by at least +15 F1 points (achieved: 0.879 vs 0.714).
- **Automate ~87%** of comment moderation decisions to save manual review
  time, while still handling sarcasm & slang edge cases.

## 🧠 Architecture — Orchestrating 2 AI Techniques

The system **orchestrates two models** (both outputs feed into the fusion
layer). **Sarcasm is detected from the *contrast*** between **surface praise
words** (lexicon) and the model's **toxicity score** — not from a single model
alone.

### Architecture Diagram

```
              INPUT (raw comment)
                       │
        ┌──────────────▼───────────────┐
        │  PREPROCESS                   │
        │  clean → SLANG NORMALIZATION │ ← kamus-alay  (edge case: SLANG)
        │  (kamus-alay)                 │
        └──────────────┬───────────────┘
           clean text  │
      ┌─────────────────┴─────────────────┐
      ▼                                   ▼
┌───────────────────┐            ┌────────────────────┐
│ TECHNIQUE 1       │            │ TECHNIQUE 2        │
│ Literal sentiment │            │ Toxicity           │
│ TF-IDF + LogReg   │            │ TF-IDF + LogReg    │
│ (SmSA dataset)    │            │ (Ibrohim dataset)  │
└─────────┬─────────┘            └─────────┬──────────┘
   sentiment (+/−/0)              toxic score (0..1)
          └────────────────┬────────────────┘
                           ▼
              ┌────────────────────────────────────────────┐
              │  FUSION (orchestration + lexical contrast)  │
              │  high toxicity             → NEGATIVE        │
              │  praise words + high tox   → SARCASM         │ ← edge case
              │                             → NEGATIVE        │
              │  negative sentiment        → NEGATIVE       │
              │  otherwise                 → SAFE            │
              └────────────┬───────────────────────────────┘
                           ▼
         OUTPUT JSON {label, toxicity_score, sentiment,
                      sarcasm_detected, reason, explanation, status}
```

> **Input Layer** (Streamlit/REST) → **Preprocessing** (slang normalization) →
> **Inference** (2 parallel models) → **Output** (fusion + trigger-word explanation).

| Component | Technique | Dataset |
|---|---|---|
| Slang normalization | Lexical normalization | [kamus-alay](https://github.com/nasalsabila/kamus-alay) (3,592 words) |
| Technique 1 — Sentiment | TF-IDF + Logistic Regression | [IndoNLU SmSA](https://github.com/IndoNLP/indonlu) |
| Technique 2 — Toxicity | TF-IDF + Logistic Regression | [Ibrohim & Budi 2019](https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection) (13,169 tweets) |
| Comment-type categories | TF-IDF + One-vs-Rest LogReg (multi-label) | Ibrohim (labels HS/Abusive/Individual/Group/SARA) |

**Negative comment categories** (multi-label): *Profanity/Obscenity, Hate
Speech, Bullying (targeting individuals), Group Hate, SARA* — plus the
*Sarcasm* tag from the fusion layer.

## 📊 Evaluation Results

Stratified 80/20 split, no leakage. Exact values are in `models/metrics.json`.

| Model | Accuracy | Precision | Recall | F1-Score | Majority Baseline F1 |
|---|---|---|---|---|---|
| **Toxicity** (binary, Ibrohim dataset) | 0.866 | 0.882 | 0.876 | **0.879** | 0.714 |
| **Sentiment** (3 classes, macro avg) | 0.881 | 0.836 | 0.872 | **0.852** | 0.246 |
| **Category** (multi-label, 5 labels) | — | 0.872 (micro) | 0.604 (micro) | **0.714** (micro) | — |

The toxicity & sentiment models **beat the baseline** `DummyClassifier(most_frequent)`
significantly — proof the models learn patterns rather than guessing the
majority class. The category model (multi-label) is optimized for **precision**
to avoid mislabeling comment types.

**Honest analysis (edge cases):**
- **Slang** is handled by kamus-alay normalization in preprocessing (e.g. `bgt→banget`,
  `gblk→goblok`) — proven effective.
- **Sarcasm** is handled by the fusion layer: the system flags sarcasm when
  **surface praise words** (lexicon: *bagus, mantap, keren, …*) appear **together
  with** a **high toxicity** score from the model — that contrast is its
  signature (*"bagus banget, baru 5 menit rusak"*).
- **Honest limitations:** sarcasm that does **not** use explicit praise words,
  or whose negative content is too subtle to trigger the toxicity model, can
  still slip through. This is a limitation of the word-based (TF-IDF) approach
  compared to deep semantic models (e.g. IndoBERT) — a candidate for future work.

## 🔄 Development Pipeline (Collect → Build → Evaluate)

1. **Collect** — 3 credible data sources with consistent labels: toxicity (Ibrohim
   & Budi 2019), sentiment (IndoNLU SmSA), slang dictionary (kamus-alay). Stratified
   80/20 split with **no leakage** (`train_test_split(stratify=y)`).
2. **Build** — preprocessing (slang normalization) → TF-IDF (1–2 grams, `class_weight="balanced"`)
   → Logistic Regression, two parallel models + orchestration fusion layer.
3. **Evaluate** — Accuracy/Precision/Recall/F1 + **baseline comparison**
   (`DummyClassifier`) to prove validation **beats the baseline**, plus error
   analysis (edge cases & honest limitations above).

## 🛡️ Robustness & Operations

- **REST API** JSON payload (HTTP POST) as the standard communication bridge.
- **Try-Except** in the API (`src/api.py`) → internal errors are handled as
  human-readable HTTP 500, **the server doesn't crash**.
- **Input validation (containment)** → non-string / empty / wrong-field inputs
  are rejected with **HTTP 400** + a clear message (not a raw 422).
- **User feedback** → **loading spinner** & human-readable error messages in
  the Streamlit UI (`st.spinner`, `st.error(icon=...)`).

## 📁 Repo Structure

```
toxic-comment-filter/
├── data/
│   ├── raw/            # raw datasets (not committed; see data/raw/README.md)
│   └── processed/      # slang_dict.json (slim, committed)
├── models/             # toxic_clf.pkl, sentiment_clf.pkl, metrics.json
├── src/
│   ├── config.py       # centralized paths
│   ├── preprocess.py   # clean + slang normalization (optional stemming)
│   ├── train.py        # train 2 models + evaluate
│   ├── predict.py      # CORE orchestration/fusion (used by UI & API)
│   └── api.py          # FastAPI REST endpoint
├── notebooks/eda.ipynb
├── app.py              # Streamlit UI
├── requirements.txt
└── README.md
```

## ▶ How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the datasets (see data/raw/README.md), then train the models
python src/train.py            # generates models/*.pkl + metrics.json

# 3a. Run the web UI
streamlit run app.py           # open http://localhost:8501

# 3b. Run the REST API
uvicorn src.api:app --reload --port 8000   # docs: http://localhost:8000/docs
```

## 🔌 REST API Documentation

### `POST /predict`
Request (JSON):
```json
{ "text": "Bagus banget barangnya, baru 5 menit mati total" }
```
Response **200 OK**:
```json
{
  "status": 200,
  "input": "Bagus banget barangnya, baru 5 menit mati total",
  "normalized": "bagus banget barangnya baru menit mati total",
  "label": "NEGATIF",
  "toxicity_score": 0.6861,
  "sentiment": "negatif",
  "sentiment_confidence": 0.578,
  "sarcasm_detected": true,
  "reason": "Terdeteksi sarkasme: memakai kata positif secara literal, tapi bermuatan negatif/toxic."
}
```
Response **400 Bad Request** (invalid payload):
```json
{ "status": 400, "error": "Field 'text' wajib berupa string tidak kosong." }
```
Response **500** — internal errors are handled (server doesn't crash), human-readable message.

## 🔗 Links
- **Live demo (Streamlit):** _TODO — fill in after deployment_
- **Medium article:** _TODO_
- **GitHub repo:** _TODO_

## 👥 Team Members
| Name | NIM |
|---|---|
| Anisa Mufida Tsuroyya | 24110300032 |
| Alyasa Pradipta Haikal Waluyo | 24110300012 |
| Hafiz Nur Rizki | 24110300038 |

## 📚 References
- Ibrohim, M.O. & Budi, I. (2019). *Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter*. ALW3, ACL.
- Salsabila, N.A., et al. (2018). *Colloquial Indonesian Lexicon*. IALP.
- Wilie, B., et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian NLU*. AACL-IJCNLP.
