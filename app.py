"""
UI Streamlit — Penyaring Komentar Negatif Media Sosial (Topik #13).

Satu link, jalan di browser siapa pun tanpa install. Memanggil src/predict.py
(logika yang sama dengan REST API), lengkap dengan loading spinner,
penanganan error human-readable, dan penjelasan "kenapa" (kata pemicu).

Ikon memakai Material Symbols bawaan Streamlit (:material/...:), bukan emoji.

Jalankan lokal:  streamlit run app.py
"""
import json
import streamlit as st

from src.predict import predict

st.set_page_config(page_title="Penyaring Komentar Negatif",
                   page_icon=":material/shield:", layout="centered")

st.title(":material/shield: Penyaring Komentar Negatif Media Sosial")
st.caption("Orkestrasi 2 model AI — **Sentimen literal x Toxicity** — dengan "
           "penanganan edge case **sarkasme** & **slang** (bahasa Indonesia).")

with st.expander(":material/info: Cara kerja (arsitektur)"):
    st.markdown(
        "1. **Preprocess** -> normalisasi *slang* (kamus-alay) menangani edge case slang.\n"
        "2. **Teknik 1 — Sentimen** -> menilai nada literal (positif/negatif/netral).\n"
        "3. **Teknik 2 — Toxicity** -> menilai muatan kasar/toxic.\n"
        "4. **Fusion** -> *sarkasme* terdeteksi saat ada kata **pujian** tapi toxicity **tinggi** "
        "(mis. *\"bagus banget, baru 5 menit rusak\"*)."
    )


def badges(words, color):
    """Render daftar kata sebagai badge berwarna (markdown)."""
    if not words:
        return "_(tidak ada)_"
    return " ".join(f":{color}-background[{w}]" for w in words)


CONTOH = {
    "Sarkasme": "Bagus banget barangnya, baru 5 menit langsung mati total",
    "Toxic": "dasar goblok gak becus kerja",
    "Positif": "Terima kasih kak, pelayanannya ramah dan cepat",
    "Keluhan": "Barang oke, pengiriman agak lama",
}

st.write("**Coba contoh:**")
cols = st.columns(len(CONTOH))
if "text" not in st.session_state:
    st.session_state.text = CONTOH["Sarkasme"]
for col, (nama, teks) in zip(cols, CONTOH.items()):
    if col.button(nama, use_container_width=True):
        st.session_state.text = teks

text = st.text_area("Komentar yang ingin dicek:", key="text", height=100)

if st.button("Analisis Komentar", type="primary", use_container_width=True,
             icon=":material/search:"):
    if not text.strip():
        st.warning("Mohon masukkan komentar terlebih dahulu.",
                   icon=":material/warning:")
    else:
        try:
            with st.spinner("Menganalisis... (normalisasi slang -> sentimen -> toxicity -> fusi)"):
                result = predict(text)

            if result.get("status") != 200:
                st.error(f"Gagal memproses: {result.get('error', 'input tidak valid')}",
                         icon=":material/error:")
            else:
                # --- Label utama ---
                if result["label"] == "NEGATIF":
                    st.error(f"**{result['label']}** — {result['reason']}",
                             icon=":material/block:")
                else:
                    st.success(f"**{result['label']}** — {result['reason']}",
                               icon=":material/check_circle:")

                # --- Kategori jenis komentar ---
                cats = result.get("categories", [])
                if cats:
                    st.markdown(":material/label: **Kategori:** " +
                                " ".join(f":violet-background[{c}]" for c in cats))

                if result["sarcasm_detected"]:
                    st.warning("**Sarkasme terdeteksi** — tampak positif secara literal, "
                               "tapi maksudnya negatif.",
                               icon=":material/theater_comedy:")

                # --- Metrik ---
                c1, c2, c3 = st.columns(3)
                c1.metric("Skor Toxicity", f"{result['toxicity_score']:.2f}")
                c2.metric("Sentimen", result["sentiment"].capitalize())
                c3.metric("Confidence", f"{result['sentiment_confidence']:.2f}")

                # --- Penjelasan "kenapa" (kata pemicu) ---
                exp = result.get("explanation", {})
                st.markdown("##### :material/lightbulb: Kenapa keputusan ini?")
                if exp.get("toxic_keywords"):
                    st.markdown("Kata **toxic** pemicu: " +
                                badges(exp["toxic_keywords"], "red"))
                st.markdown("Kata pendukung **sentimen**: " +
                            badges(exp.get("sentiment_keywords", []), "blue"))
                if exp.get("positive_cues"):
                    st.markdown("Kata **pujian** terdeteksi (untuk cek sarkasme): " +
                                badges(exp["positive_cues"], "green"))

                st.caption(f"Teks ter-normalisasi: `{result['normalized']}`")

                with st.expander(":material/data_object: Respons JSON (kontrak REST API)"):
                    st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")
        except FileNotFoundError as e:
            st.error(f"Model belum dilatih. {e}", icon=":material/error:")
        except Exception as e:  # robustness: tidak silent failure
            st.error(f"Terjadi kesalahan tak terduga: {e}", icon=":material/error:")

st.divider()
st.caption("UAS Artificial Intelligence (CIK4104) · AI03 Team 6 · Topik #13 · "
           "Dataset: Ibrohim & Budi 2019 · Kamus slang: nasalsabila/kamus-alay")
