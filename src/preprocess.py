"""
Preprocessing teks bahasa Indonesia untuk media sosial.

Pipeline: clean -> normalisasi slang (kamus-alay) -> stemming (Sastrawi).
Normalisasi slang di sinilah yang menangani EDGE CASE SLANG
(mis. "gblk" -> "goblok", "bgt" -> "banget") sebelum masuk ke model.

Objek berat (kamus slang & stemmer) di-load sekali (lazy singleton) agar
training/inference tidak membangun ulang tiap panggilan.
"""
import re
import json
import functools
import pandas as pd

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

try:
    from . import config
except ImportError:  # dijalankan sebagai skrip lepas (python src/preprocess.py)
    import config

# ---------------------------------------------------------------------------
# Singleton: kamus slang & stemmer
# ---------------------------------------------------------------------------
_slang_dict = None
_stemmer = None


def get_slang_dict() -> dict:
    """
    Muat kamus-alay {slang: formal} sekali saja.

    Prioritas: data/processed/slang_dict.json (ramping, di-commit) supaya
    aplikasi jalan saat deploy tanpa CSV mentah. Kalau JSON belum ada,
    dibangun dari CSV mentah lalu di-cache ke JSON.
    """
    global _slang_dict
    if _slang_dict is not None:
        return _slang_dict

    if config.SLANG_DICT_JSON.exists():
        with open(config.SLANG_DICT_JSON, encoding="utf-8") as f:
            _slang_dict = json.load(f)
        return _slang_dict

    # Bangun dari CSV mentah (hanya saat training/dev di mesin lokal)
    df = pd.read_csv(config.KAMUS_ALAY_CSV)
    df = df.dropna(subset=["slang", "formal"])
    # kalau satu slang punya banyak bentuk formal, ambil yang pertama
    _slang_dict = {
        str(s).lower().strip(): str(f).lower().strip()
        for s, f in zip(df["slang"], df["formal"])
    }
    config.SLANG_DICT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(config.SLANG_DICT_JSON, "w", encoding="utf-8") as f:
        json.dump(_slang_dict, f, ensure_ascii=False)
    return _slang_dict


def get_stemmer():
    global _stemmer
    if _stemmer is None:
        _stemmer = StemmerFactory().create_stemmer()
    return _stemmer


# ---------------------------------------------------------------------------
# Langkah-langkah preprocessing
# ---------------------------------------------------------------------------
_re_url = re.compile(r"http\S+|www\.\S+")
_re_user = re.compile(r"\buser\b|\brt\b|\burl\b|@\w+")  # token anonimisasi dataset
_re_nonalpha = re.compile(r"[^a-z\s]")
_re_spaces = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, buang URL/mention/RT, sisakan huruf + spasi."""
    text = str(text).lower()
    text = _re_url.sub(" ", text)
    text = _re_user.sub(" ", text)
    text = _re_nonalpha.sub(" ", text)
    text = _re_spaces.sub(" ", text).strip()
    return text


def normalize_slang(text: str) -> str:
    """Ganti tiap kata slang dengan bentuk bakunya (edge case: slang)."""
    slang = get_slang_dict()
    return " ".join(slang.get(tok, tok) for tok in text.split())


@functools.lru_cache(maxsize=100_000)
def _stem_word(word: str) -> str:
    """Cache stem per-kata: mempercepat stemming ribuan dokumen."""
    return get_stemmer().stem(word)


def stem_text(text: str) -> str:
    return " ".join(_stem_word(w) for w in text.split())


def preprocess(text: str, do_stem: bool = False) -> str:
    """
    Pipeline: clean -> normalisasi slang -> (opsional) stemming.

    do_stem default MATI: Sastrawi stemming pada teks nyata hanya ~4-5 dok/detik
    (13k dok ~48 menit) sementara gain akurasi untuk TF-IDF marginal. Normalisasi
    slang (penanganan edge case utama) tetap aktif & cepat. Aktifkan do_stem=True
    hanya bila ingin bereksperimen.
    """
    text = clean_text(text)
    text = normalize_slang(text)
    if do_stem:
        text = stem_text(text)
    return text


if __name__ == "__main__":
    demo = "Bagus bgt barangnya... br 5 menit MATI TOTAL 🙄 @toko_abal parah gblk"
    print("RAW   :", demo)
    print("CLEAN :", clean_text(demo))
    print("SLANG :", normalize_slang(clean_text(demo)))
    print("FINAL :", preprocess(demo))
