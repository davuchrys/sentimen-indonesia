---
title: Sentimen Bahasa Indonesia
emoji: 💬
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Tebak sentimen kalimat Indonesia dengan IndoBERT
models:
- davuchrys/indobert-smsa-sentiment
---

Demo IndoBERT yang di-fine-tune pada SmSA (IndoNLU) untuk sentimen tiga kelas: positif, netral, negatif.

Model berjalan di browser lewat Transformers.js memakai versi ONNX int8. Kalimat yang ditulis pengunjung tidak dikirim ke server.

Macro-F1 pada data test SmSA: baseline TF-IDF + Logistic Regression **71,7%**, IndoBERT **88,9%**. Versi int8 di demo ini diukur langsung di Chrome dan memberi label yang sama dengan model asli fp32 pada semua 500 teks.

- **Model:** https://huggingface.co/davuchrys/indobert-smsa-sentiment
- **Kode, notebook training, dan laporan:** https://github.com/davuchrys/sentimen-indonesia
