"""Konfigurasi path & konstanta terpusat untuk seluruh pipeline."""
from pathlib import Path

# Root proyek = folder induk dari src/
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# --- File dataset mentah ---
TOXIC_CSV = DATA_RAW / "data_toxic.csv"          # Ibrohim & Budi 2019
KAMUS_ALAY_CSV = DATA_RAW / "kamus_alay.csv"      # nasalsabila/kamus-alay
SMSA_TRAIN_TSV = DATA_RAW / "smsa_train.tsv"      # IndoNLU SmSA
SMSA_VALID_TSV = DATA_RAW / "smsa_valid.tsv"

# Kamus slang ramping (JSON) — di-commit agar tersedia saat runtime deploy
# tanpa perlu unduh CSV mentah 3 MB.
SLANG_DICT_JSON = DATA_PROCESSED / "slang_dict.json"

# --- Artefak model ---
MODEL_TOXIC = MODELS_DIR / "toxic_clf.pkl"        # Teknik 2: toxicity
MODEL_SENTIMENT = MODELS_DIR / "sentiment_clf.pkl"  # Teknik 1: sentimen literal
MODEL_CATEGORY = MODELS_DIR / "category_clf.pkl"  # multi-label jenis komentar negatif
METRICS_JSON = MODELS_DIR / "metrics.json"

# Kategori jenis komentar negatif (multi-label) — tiap label = gabungan (OR)
# beberapa kolom mentah dataset Ibrohim. URUTAN dipakai konsisten train↔predict.
CATEGORY_LABELS = [
    ("Kata Kasar / Jorok", ["Abusive"]),
    ("Ujaran Kebencian", ["HS"]),
    ("Bullying (serang individu)", ["HS_Individual"]),
    ("Kebencian Kelompok", ["HS_Group"]),
    ("SARA (agama/ras/fisik/gender)", ["HS_Religion", "HS_Race", "HS_Physical", "HS_Gender"]),
]

# --- Ambang keputusan (dituning saat training) ---
TOXIC_THRESHOLD = 0.5   # >= dianggap toxic
RANDOM_STATE = 42
