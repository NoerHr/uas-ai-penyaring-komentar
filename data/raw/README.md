# Dataset Mentah (tidak di-commit)

File CSV/TSV di folder ini **tidak di-commit** (lihat `.gitignore`) karena besar.
Unduh ulang dengan perintah berikut sebelum menjalankan `python src/train.py`.

```bash
# 1. Toxicity — Ibrohim & Budi 2019 (13.169 tweet)
curl -L -o data_toxic.csv \
  https://raw.githubusercontent.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection/master/re_dataset.csv

# 2. Kamus slang — nasalsabila/kamus-alay (3.592 kata)
curl -L -o kamus_alay.csv \
  https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/colloquial-indonesian-lexicon.csv

# 3. Sentimen — IndoNLU SmSA
curl -L -o smsa_train.tsv \
  https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/train_preprocess.tsv
curl -L -o smsa_valid.tsv \
  https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/valid_preprocess.tsv
```

> Catatan: `models/*.pkl` dan `data/processed/slang_dict.json` **di-commit** agar
> aplikasi Streamlit berjalan tanpa perlu mengunduh dataset besar ini.

## Sitasi
- Ibrohim, M.O. & Budi, I. (2019). *Multi-label Hate Speech and Abusive Language
  Detection in Indonesian Twitter*. ALW3, ACL.
- Salsabila, N.A. dkk. (2018). *Colloquial Indonesian Lexicon*. IALP.
- Wilie, B. dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating
  Indonesian Natural Language Understanding*. AACL-IJCNLP.
