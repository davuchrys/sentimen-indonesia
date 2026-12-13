---
title: Sentimen Bahasa Indonesia
emoji: 💬
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Indonesian sentiment analysis with IndoBERT
models:
- davuchrys/indobert-smsa-sentiment
---

**English:** This demo classifies Indonesian text as positive, neutral, or negative with IndoBERT fine-tuned on SmSA (IndoNLU). The int8 ONNX model runs in your browser through Transformers.js, so your text is not sent to a server. Test macro-F1 is **88.9%**, compared with **71.7%** for a tuned TF-IDF and logistic regression baseline. The interface is available in English and Indonesian.

**Bahasa Indonesia:** Demo IndoBERT yang di-fine-tune pada SmSA (IndoNLU) untuk sentimen tiga kelas: positif, netral, negatif.

Model berjalan di browser lewat Transformers.js memakai versi ONNX int8. Kalimat yang ditulis pengunjung tidak dikirim ke server.

Macro-F1 pada data test SmSA: baseline TF-IDF + Logistic Regression **71,7%**, IndoBERT **88,9%**. Versi int8 di demo ini diukur langsung di Chrome dan memberi label yang sama dengan model asli fp32 pada semua 500 teks.

- **Model:** https://huggingface.co/davuchrys/indobert-smsa-sentiment
- **Kode, notebook training, dan laporan:** https://github.com/davuchrys/sentimen-indonesia
