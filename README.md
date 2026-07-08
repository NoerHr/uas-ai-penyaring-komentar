<!-- BADGES -->
![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-red)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

# 🛡️ Penyaring Komentar Negatif Media Sosial (Bahasa Indonesia)

Proyek **UAS Artificial Intelligence (CIK4104)** — Topik #13.
Sistem end-to-end untuk **menyaring komentar negatif** di media sosial, dengan
penanganan khusus dua *edge case* yang paling sulit: **sarkasme** dan **slang**.

> Doktrin proyek: *"Model dengan akurasi 99% tidak ada harganya jika pengguna
> akhir tidak bisa berinteraksi dengannya."* — karena itu sistem ini
> **live, punya REST API, dan tangguh terhadap input buruk**, bukan sekadar
> notebook.

## 🎯 Masalah (Measurable Goal)

Moderasi komentar manual tidak scalable. Model klasifikasi biasa **gagal pada
sarkasme** — kalimat yang secara literal positif tapi bermakna negatif
(*"bagus banget, baru 5 menit rusak"*) — dan **gagal pada slang** alay
(*"gblk", "bgt"*).

**Measurable Goal (konkret):**
- Menyaring komentar negatif dengan **F1-Score ≥ 0.85** (tercapai: **0.879**).
- **Melampaui baseline** kelas-mayoritas minimal +15 poin F1 (tercapai: 0.879 vs 0.714).
- **Mengotomatiskan ~87%** keputusan moderasi komentar sehingga menghemat
  waktu review manual, dengan tetap menangani edge case sarkasme & slang.

## 🧠 Arsitektur — Orkestrasi 2 Teknik AI

Sistem **mengorkestrasi dua model** (output keduanya menjadi input bagi layer
fusi). **Sarkasme dideteksi dari *kontras*** antara **kata pujian permukaan**
(leksikon) dan **skor toxicity** model — bukan dari satu model tunggal.

### Diagram Arsitektur

```
              INPUT (komentar mentah)
                       │
        ┌──────────────▼───────────────┐
        │  PREPROCESS                   │
        │  clean → NORMALISASI SLANG    │ ← kamus-alay  (edge case: SLANG)
        │  (kamus-alay)                 │
        └──────────────┬───────────────┘
           teks bersih │
      ┌─────────────────┴─────────────────┐
      ▼                                   ▼
┌───────────────────┐            ┌────────────────────┐
│ TEKNIK 1          │            │ TEKNIK 2           │
│ Sentimen literal  │            │ Toxicity           │
│ TF-IDF + LogReg   │            │ TF-IDF + LogReg    │
│ (dataset SmSA)    │            │ (dataset Ibrohim)  │
└─────────┬─────────┘            └─────────┬──────────┘
   sentimen (+/−/0)                skor toxic (0..1)
          └────────────────┬────────────────┘
                           ▼
              ┌────────────────────────────────────────────┐
              │  FUSION (orkestrasi + kontras leksikal)     │
              │  toxic tinggi              → NEGATIF         │
              │  kata pujian + toxic tinggi → SARKASME       │ ← edge case
              │                             → NEGATIF         │
              │  sentimen negatif          → NEGATIF         │
              │  selainnya                 → AMAN            │
              └────────────┬───────────────────────────────┘
                           ▼
         OUTPUT JSON {label, toxicity_score, sentiment,
                      sarcasm_detected, reason, explanation, status}
```

> **Input Layer** (Streamlit/REST) → **Preprocessing** (normalisasi slang) →
> **Inference** (2 model paralel) → **Output** (fusi + penjelasan kata pemicu).

| Komponen | Teknik | Dataset |
|---|---|---|
| Normalisasi slang | Lexical normalization | [kamus-alay](https://github.com/nasalsabila/kamus-alay) (3.592 kata) |
| Teknik 1 — Sentimen | TF-IDF + Logistic Regression | [IndoNLU SmSA](https://github.com/IndoNLP/indonlu) |
| Teknik 2 — Toxicity | TF-IDF + Logistic Regression | [Ibrohim & Budi 2019](https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection) (13.169 tweet) |
| Kategori jenis komentar | TF-IDF + One-vs-Rest LogReg (multi-label) | Ibrohim (label HS/Abusive/Individual/Group/SARA) |

**Kategori jenis komentar negatif** (multi-label): *Kata Kasar/Jorok, Ujaran
Kebencian, Bullying (serang individu), Kebencian Kelompok, SARA* — plus tag
*Sarkasme* dari layer fusi.

## 📊 Hasil Evaluasi

Split stratified 80/20, tanpa leakage. Nilai persis ada di `models/metrics.json`.

| Model | Accuracy | Precision | Recall | F1-Score | Baseline F1 (mayoritas) |
|---|---|---|---|---|---|
| **Toxicity** (biner, dataset Ibrohim) | 0.866 | 0.882 | 0.876 | **0.879** | 0.714 |
| **Sentimen** (3 kelas, macro avg) | 0.881 | 0.836 | 0.872 | **0.852** | 0.246 |
| **Kategori** (multi-label, 5 label) | — | 0.872 (micro) | 0.604 (micro) | **0.714** (micro) | — |

Model toxicity & sentimen **melampaui baseline** `DummyClassifier(most_frequent)`
secara signifikan — bukti model belajar pola, bukan menebak kelas terbanyak.
Model kategori (multi-label) dioptimalkan untuk **presisi** agar tidak salah
melabeli jenis komentar.

**Analisis kejujuran (edge case):**
- **Slang** ditangani normalisasi kamus-alay di preprocessing (mis. `bgt→banget`,
  `gblk→goblok`) — terbukti efektif.
- **Sarkasme** ditangani layer fusi: sistem menandai sarkasme saat muncul
  **kata pujian permukaan** (leksikon: *bagus, mantap, keren, …*) **bersamaan
  dengan** skor **toxicity tinggi** dari model — kontras inilah cirinya
  (*"bagus banget, baru 5 menit rusak"*).
- **Limitasi jujur:** sarkasme yang **tidak** memakai kata pujian eksplisit,
  atau yang muatan negatifnya terlalu halus sehingga model toxicity tidak
  terpicu, masih bisa lolos. Ini keterbatasan pendekatan berbasis kata (TF-IDF)
  dibanding model semantik dalam (mis. IndoBERT) — kandidat pengembangan lanjutan.

## 🔄 Pipeline Pengembangan (Collect → Build → Evaluate)

1. **Collect** — 3 sumber data kredibel dengan label konsisten: toxicity (Ibrohim
   & Budi 2019), sentimen (IndoNLU SmSA), kamus slang (kamus-alay). Split
   stratified 80/20 **tanpa leakage** (`train_test_split(stratify=y)`).
2. **Build** — preprocessing (normalisasi slang) → TF-IDF (1–2 gram, `class_weight="balanced"`)
   → Logistic Regression, dua model paralel + layer fusi orkestrasi.
3. **Evaluate** — Accuracy/Precision/Recall/F1 + **pembanding baseline**
   (`DummyClassifier`) untuk membuktikan validasi **melampaui baseline**, plus
   analisis kesalahan (edge case & limitasi jujur di atas).

## 🛡️ Robustness & Operasionalisasi

- **REST API** payload JSON (HTTP POST) sebagai jembatan komunikasi standar.
- **Try-Except** di API (`src/api.py`) → error internal ditangani jadi HTTP 500
  human-readable, **server tidak crash**.
- **Validasi input (containment)** → input bukan-string / kosong / field salah
  ditolak dengan **HTTP 400** + pesan jelas (bukan 422 mentah).
- **User feedback** → **loading spinner** & pesan error human-readable di UI
  Streamlit (`st.spinner`, `st.error(icon=...)`).

## 📁 Struktur Repo

```
toxic-comment-filter/
├── data/
│   ├── raw/            # dataset mentah (tidak di-commit; lihat data/raw/README.md)
│   └── processed/      # slang_dict.json (ramping, di-commit)
├── models/             # toxic_clf.pkl, sentiment_clf.pkl, metrics.json
├── src/
│   ├── config.py       # path terpusat
│   ├── preprocess.py   # clean + normalisasi slang (stemming opsional)
│   ├── train.py        # latih 2 model + evaluasi
│   ├── predict.py      # CORE orkestrasi/fusion (dipakai UI & API)
│   └── api.py          # FastAPI REST endpoint
├── notebooks/eda.ipynb
├── app.py              # Streamlit UI
├── requirements.txt
└── README.md
```

## ▶ Cara Menjalankan

```bash
# 1. Install dependency
pip install -r requirements.txt

# 2. Unduh dataset (lihat data/raw/README.md), lalu latih model
python src/train.py            # menghasilkan models/*.pkl + metrics.json

# 3a. Jalankan UI web
streamlit run app.py           # buka http://localhost:8501

# 3b. Jalankan REST API
uvicorn src.api:app --reload --port 8000   # dokumentasi: http://localhost:8000/docs
```

## 🔌 Dokumentasi REST API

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
Response **400 Bad Request** (payload tidak valid):
```json
{ "status": 400, "error": "Field 'text' wajib berupa string tidak kosong." }
```
Response **500** — error internal ditangani (server tidak crash), pesan human-readable.

## 🔗 Tautan
- **Live demo (Streamlit):** _TODO — isi setelah deploy_
- **Artikel Medium:** _TODO_
- **Repo GitHub:** _TODO_

## 👥 Anggota Kelompok
| Nama | NIM |
|---|---|
| Anisa Mufida Tsuroyya | 24110300032 |
| Alyasa Pradipta Haikal Waluyo | 24110300012 |
| Hafiz Nur Rizki | 24110300038 |

## 📚 Referensi
- Ibrohim, M.O. & Budi, I. (2019). *Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter*. ALW3, ACL.
- Salsabila, N.A., dkk. (2018). *Colloquial Indonesian Lexicon*. IALP.
- Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian NLU*. AACL-IJCNLP.
