"""
CORE ORKESTRASI — satu sumber kebenaran, dipakai bareng oleh Streamlit & FastAPI.

Alur (output model A jadi input layer fusi):
  teks -> preprocess (normalisasi slang)
       -> Teknik 1: sentimen literal (positif/negatif/netral)
       -> Teknik 2: skor toxicity
       -> FUSION: gabungkan kedua sinyal jadi keputusan akhir + deteksi SARKASME

Sarkasme = literal POSITIF tapi toxicity TINGGI  (mis. "bagus banget, baru 5 menit rusak").
"""
import joblib

try:
    from . import config
    from .preprocess import preprocess
except ImportError:
    import config
    from preprocess import preprocess

_toxic_model = None
_sentiment_model = None
_category_model = None

# Leksikon kata pujian "permukaan" — dipakai untuk mendeteksi tampilan literal
# yang positif. Sarkasme = kata pujian ini muncul TAPI muatannya toxic.
POSITIVE_CUES = {
    "bagus", "banget", "mantap", "mantul", "mantep", "keren", "hebat", "top",
    "recommended", "rekomen", "rekomendasi", "suka", "puas", "memuaskan",
    "ramah", "cepat", "murah", "oke", "ok", "sip", "terbaik", "best", "love",
    "senang", "berkualitas", "worth", "amazing", "wow", "gokil", "joss",
    "nyaman", "enak", "lezat", "cakep", "cantik", "ganteng", "baik", "sopan",
    "kualitas", "memukau", "mengesankan", "sempurna", "juara", "istimewa",
}


def _load():
    """Lazy-load semua model sekali saja."""
    global _toxic_model, _sentiment_model, _category_model
    if _toxic_model is None:
        if not config.MODEL_TOXIC.exists() or not config.MODEL_SENTIMENT.exists():
            raise FileNotFoundError(
                "Model belum ada. Jalankan dulu: python src/train.py"
            )
        _toxic_model = joblib.load(config.MODEL_TOXIC)
        _sentiment_model = joblib.load(config.MODEL_SENTIMENT)
        if config.MODEL_CATEGORY.exists():
            _category_model = joblib.load(config.MODEL_CATEGORY)
    return _toxic_model, _sentiment_model, _category_model


def _detect_categories(cleaned: str) -> list:
    """Prediksi jenis komentar negatif (multi-label). Balikkan daftar nama kategori."""
    if _category_model is None:
        return []
    proba = _category_model.predict_proba([cleaned])[0]
    names = [name for (name, _), p in zip(config.CATEGORY_LABELS, proba) if p >= 0.5]
    return names


def _top_words(pipeline, text: str, class_index: int, top_n: int = 5) -> list:
    """
    Explainability: kata/frasa yang paling mendorong keputusan model untuk
    kelas tertentu. Kontribusi tiap fitur = nilai TF-IDF x koefisien LogReg.
    """
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    vec = pipeline.named_steps["tfidf"].transform([text])
    coef = clf.coef_[class_index]
    contrib = vec.multiply(coef).tocoo()
    pairs = [(col, val) for col, val in zip(contrib.col, contrib.data) if val > 0]
    pairs.sort(key=lambda p: p[1], reverse=True)
    names = tfidf.get_feature_names_out()
    return [str(names[col]) for col, _ in pairs[:top_n]]


def _fmt(words: list) -> str:
    return ", ".join(words) if words else "-"


def predict(text: str) -> dict:
    """Prediksi 1 komentar. Selalu balikkan dict berisi status 200/400."""
    if not isinstance(text, str) or not text.strip():
        return {"status": 400, "error": "Field 'text' wajib berupa string tidak kosong."}

    toxic_model, sentiment_model, _ = _load()
    cleaned = preprocess(text, do_stem=False)

    # Guard: setelah dibersihkan bisa jadi kosong (mis. cuma emoji/URL)
    if not cleaned:
        return {
            "status": 200, "input": text, "normalized": "",
            "label": "AMAN", "toxicity_score": 0.0,
            "sentiment": "netral", "sentiment_confidence": 0.0,
            "sarcasm_detected": False, "categories": [],
            "reason": "Teks tidak mengandung kata bermakna setelah dibersihkan.",
        }

    # --- Teknik 2: Toxicity ---
    tox_proba = float(toxic_model.predict_proba([cleaned])[0][1])
    is_toxic = tox_proba >= config.TOXIC_THRESHOLD

    # --- Teknik 1: Sentimen literal ---
    sent_classes = sentiment_model.classes_
    sent_proba = sentiment_model.predict_proba([cleaned])[0]
    idx = sent_proba.argmax()
    sentiment = str(sent_classes[idx])
    sent_conf = float(sent_proba[idx])

    # --- FUSION: orkestrasi kedua sinyal + kontras leksikal ---
    # Sinyal "literal positif": ada kata pujian permukaan.
    positive_cues_found = sorted(set(cleaned.split()) & POSITIVE_CUES)
    has_positive_cue = bool(positive_cues_found)
    # SARKASME = tampak positif secara literal TAPI muatannya toxic
    # (kontras antara permukaan positif dan output model toxicity).
    sarcasm = has_positive_cue and is_toxic

    # --- Explainability: kata pemicu tiap model ---
    toxic_words = _top_words(toxic_model, cleaned, 0) if is_toxic else []
    sent_words = _top_words(sentiment_model, cleaned, int(idx))

    # --- Kategori jenis komentar negatif (multi-label) ---
    categories = []
    if is_toxic:
        label = "NEGATIF"
        categories = _detect_categories(cleaned) or ["Toxic (umum)"]
        if sarcasm:
            reason = (f"Terdeteksi SARKASME — memakai kata pujian "
                      f"({_fmt(positive_cues_found)}) tapi konteksnya bermuatan "
                      f"toxic/negatif (pemicu: {_fmt(toxic_words)}).")
        else:
            reason = (f"NEGATIF karena mengandung bahasa toxic/kasar "
                      f"(kata pemicu: {_fmt(toxic_words)}).")
    elif sentiment == "negatif":
        label = "NEGATIF"
        categories = ["Keluhan / Sentimen Negatif"]
        reason = (f"NEGATIF karena sentimennya negatif/keluhan (non-toxic) "
                  f"— kata pemicu: {_fmt(sent_words)}.")
    else:
        label = "AMAN"
        reason = (f"AMAN — tidak ada muatan toxic, nada cenderung {sentiment} "
                  f"(kata pendukung: {_fmt(sent_words)}).")

    if sarcasm and "Sarkasme" not in categories:
        categories = ["Sarkasme"] + categories

    return {
        "status": 200,
        "input": text,
        "normalized": cleaned,
        "label": label,
        "toxicity_score": round(tox_proba, 4),
        "sentiment": sentiment,
        "sentiment_confidence": round(sent_conf, 4),
        "sarcasm_detected": sarcasm,
        "categories": categories,
        "reason": reason,
        "explanation": {
            "toxic_keywords": toxic_words,
            "sentiment_keywords": sent_words,
            "positive_cues": positive_cues_found,
        },
    }


if __name__ == "__main__":
    import json
    for t in [
        "Bagus banget barangnya, baru 5 menit langsung mati total",
        "Terima kasih kak, pelayanannya ramah dan cepat",
        "dasar goblok gak becus kerja",
        "Barang oke, pengiriman agak lama",
    ]:
        print(json.dumps(predict(t), ensure_ascii=False, indent=2))
