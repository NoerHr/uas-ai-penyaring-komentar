"""
Training 2 model (orkestrasi):
  Teknik 1  -> sentiment_clf.pkl  : sentimen literal (positif/negatif/netral) - SmSA
  Teknik 2  -> toxic_clf.pkl      : toxic/aman - Ibrohim & Budi 2019

Keduanya = TF-IDF + Logistic Regression (Pipeline scikit-learn).
Split stratified 80/20 TANPA leakage. Metrik disimpan ke models/metrics.json.

Jalankan: python src/train.py
"""
import json
import time
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

try:
    from . import config
    from .preprocess import preprocess
except ImportError:
    import config
    from preprocess import preprocess


def build_pipeline() -> Pipeline:
    """TF-IDF (1-2 gram) + Logistic Regression."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=config.RANDOM_STATE)),
    ])


# ---------------------------------------------------------------------------
# Loader dataset
# ---------------------------------------------------------------------------
def load_toxic() -> pd.DataFrame:
    """Label toxic = HS ATAU Abusive (1 = negatif/harus disaring)."""
    df = pd.read_csv(config.TOXIC_CSV, encoding="latin-1")
    df["label"] = ((df["HS"] == 1) | (df["Abusive"] == 1)).astype(int)
    df = df.rename(columns={"Tweet": "text"})[["text", "label"]].dropna()
    return df


def load_sentiment() -> pd.DataFrame:
    """SmSA: gabung train+valid, label positive/negative/neutral."""
    cols = ["text", "label"]
    tr = pd.read_csv(config.SMSA_TRAIN_TSV, sep="\t", header=None, names=cols)
    va = pd.read_csv(config.SMSA_VALID_TSV, sep="\t", header=None, names=cols)
    df = pd.concat([tr, va], ignore_index=True)
    mapping = {"positive": "positif", "negative": "negatif", "neutral": "netral"}
    df["label"] = df["label"].map(mapping)
    return df.dropna()


# ---------------------------------------------------------------------------
# Training + evaluasi generik
# ---------------------------------------------------------------------------
def train_and_eval(name: str, df: pd.DataFrame, out_path, average: str):
    print(f"\n{'='*60}\n[{name}] {len(df)} baris — preprocessing...")
    t0 = time.time()
    X = df["text"].map(lambda t: preprocess(t, do_stem=False))
    y = df["label"]
    print(f"  preprocessing selesai ({time.time()-t0:.1f}s)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )

    # Baseline: prediksi selalu kelas mayoritas (untuk membuktikan model
    # benar-benar melampaui baseline, bukan cuma menebak kelas terbanyak).
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr, y_tr)
    y_base = dummy.predict(X_te)
    baseline = {
        "accuracy": round(accuracy_score(y_te, y_base), 4),
        "f1": round(f1_score(y_te, y_base, average=average, zero_division=0), 4),
    }

    pipe = build_pipeline()
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)

    metrics = {
        "n_samples": int(len(df)),
        "accuracy": round(accuracy_score(y_te, y_pred), 4),
        "precision": round(precision_score(y_te, y_pred, average=average, zero_division=0), 4),
        "recall": round(recall_score(y_te, y_pred, average=average, zero_division=0), 4),
        "f1": round(f1_score(y_te, y_pred, average=average, zero_division=0), 4),
        "baseline_accuracy": baseline["accuracy"],
        "baseline_f1": baseline["f1"],
        "labels": sorted(map(str, y.unique())),
        "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
    }
    print(f"[{name}] acc={metrics['accuracy']}  prec={metrics['precision']}  "
          f"rec={metrics['recall']}  f1={metrics['f1']}  "
          f"(baseline acc={baseline['accuracy']} f1={baseline['f1']})")
    print(classification_report(y_te, y_pred, zero_division=0))

    joblib.dump(pipe, out_path)
    print(f"[{name}] model tersimpan -> {out_path}")
    return metrics


def train_categories():
    """Model multi-label: mendeteksi JENIS komentar negatif (Kasar, HS, Bullying, dst)."""
    print(f"\n{'='*60}\n[CATEGORY] multi-label — preprocessing...")
    df = pd.read_csv(config.TOXIC_CSV, encoding="latin-1")
    X = df["Tweet"].map(lambda t: preprocess(t, do_stem=False))
    Y = pd.DataFrame({
        name: (df[cols].sum(axis=1) > 0).astype(int)
        for name, cols in config.CATEGORY_LABELS
    })

    X_tr, X_te, Y_tr, Y_te = train_test_split(
        X, Y, test_size=0.2, random_state=config.RANDOM_STATE)

    # Tanpa class_weight balanced: proba lebih terkalibrasi, kategori tidak
    # over-fire (presisi > recall untuk label jenis komentar).
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
        ("clf", OneVsRestClassifier(
            LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE))),
    ])
    pipe.fit(X_tr, Y_tr)
    Y_pred = pipe.predict(X_te)

    metrics = {
        "labels": [name for name, _ in config.CATEGORY_LABELS],
        "f1_micro": round(f1_score(Y_te, Y_pred, average="micro", zero_division=0), 4),
        "f1_macro": round(f1_score(Y_te, Y_pred, average="macro", zero_division=0), 4),
        "precision_micro": round(precision_score(Y_te, Y_pred, average="micro", zero_division=0), 4),
        "recall_micro": round(recall_score(Y_te, Y_pred, average="micro", zero_division=0), 4),
    }
    print(f"[CATEGORY] f1_micro={metrics['f1_micro']}  f1_macro={metrics['f1_macro']}")
    print(classification_report(Y_te, Y_pred, target_names=metrics["labels"], zero_division=0))

    joblib.dump(pipe, config.MODEL_CATEGORY)
    print(f"[CATEGORY] model tersimpan -> {config.MODEL_CATEGORY}")
    return metrics


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = {}

    # Teknik 2 - Toxicity (biner) -> pakai average binary
    all_metrics["toxicity"] = train_and_eval(
        "TOXICITY", load_toxic(), config.MODEL_TOXIC, average="binary")

    # Teknik 1 - Sentimen (3 kelas) -> macro average
    all_metrics["sentiment"] = train_and_eval(
        "SENTIMENT", load_sentiment(), config.MODEL_SENTIMENT, average="macro")

    # Kategori jenis komentar negatif (multi-label)
    all_metrics["category"] = train_categories()

    with open(config.METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print(f"\nSemua metrik -> {config.METRICS_JSON}")


if __name__ == "__main__":
    main()
