# Indonesian Sentiment Analysis with IndoBERT

**[Live demo](https://huggingface.co/spaces/davuchrys/sentimen-bahasa-indonesia)** · **[Model](https://huggingface.co/davuchrys/indobert-smsa-sentiment)** · **[Report (PDF, English)](paper/main.pdf)**

This project classifies Indonesian reviews and comments as positive, neutral, or negative. I fine-tuned IndoBERT on the SmSA dataset (11,000 training texts) and compared it with tuned TF-IDF baselines under the same validation-only selection. IndoBERT reaches 88.9% macro-F1 on the 500-text test set, 17.2 points above logistic regression (95% bootstrap interval 12.9 to 21.9). The repository includes the training notebook, an IEEE-format report, a FastAPI service, and a demo that runs the model in the visitor's browser.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| TF-IDF + logistic regression (tuned) | 71.7% | 79.4% |
| TF-IDF + linear SVM (tuned) | 73.2% | 80.2% |
| **IndoBERT (deployed, seed 42)** | **88.9%** | **91.6%** |
| IndoBERT, mean of 5 seeds | 89.1% ± 1.0 | 91.7% ± 0.8 |

The neutral class remains the hardest: IndoBERT finds 68% of neutral texts and logistic regression 33%.

---

# Versi Bahasa Indonesia

Menebak sentimen kalimat bahasa Indonesia (positif, netral, negatif) pada dataset SmSA.

- **Coba demonya:** https://huggingface.co/spaces/davuchrys/sentimen-bahasa-indonesia
- **Model:** https://huggingface.co/davuchrys/indobert-smsa-sentiment
- **Laporan (format IEEE, bahasa Inggris):** [paper/main.pdf](paper/main.pdf)

## Hasil
Baseline TF-IDF + Logistic Regression **71,7%** → IndoBERT **88,9%** macro-F1 pada data test (500 teks). Selisihnya 17,2 poin, dengan interval bootstrap 95% antara 12,9 dan 21,9.

| Model | Macro-F1 | Akurasi |
|---|---|---|
| Tebak kelas terbanyak | 19,6% | 41,6% |
| TF-IDF + Naive Bayes | 64,4% | 69,0% |
| TF-IDF + Logistic Regression (tuned) | 71,7% | 79,4% |
| TF-IDF + Linear SVM (tuned) | 73,2% | 80,2% |
| **IndoBERT yang dipakai di demo (seed 42)** | **88,9%** | **91,6%** |
| IndoBERT, rata-rata 5 seed | 89,1% ± 1,0 | 91,7% ± 0,8 |

Metrik utamanya macro-F1 karena kelas netral hanya 10% dari data training. Semua hyperparameter, epoch, dan seed dipilih dari data validasi, bukan data test.

### Per kelas (IndoBERT seed 42)
| Kelas | Precision | Recall | F1 | F1 Logistic Regression | Jumlah teks |
|---|---|---|---|---|---|
| Positif | 93,3% | 94,2% | 93,8% | 83,8% | 208 |
| Netral | 93,8% | 68,2% | 78,9% | 47,2% | 88 |
| Negatif | 89,4% | 99,0% | 94,0% | 84,0% | 204 |

### Confusion matrix (IndoBERT seed 42)
| Asli \ Prediksi | Positif | Netral | Negatif |
|---|---|---|---|
| **Positif** | 196 | 4 | 8 |
| **Netral** | 12 | 60 | 16 |
| **Negatif** | 2 | 0 | 202 |

Kelas netral paling sulit: 28 dari 42 kesalahan IndoBERT ada di kelas ini.

### Versi int8 untuk demo
| Cara menjalankan | Macro-F1 | Akurasi | Label yang berubah dari fp32 | Sumber |
|---|---|---|---|---|
| fp32, PyTorch | 88,9% | 91,6% | - | `results/results.json` |
| int8, di browser (dipakai demo) | 88,9% | 91,6% | 0 dari 500 | `results/onnx_int8_browser.json` |
| int8, ONNX Runtime Python | 89,6% | 92,0% | 2 dari 500 | `results/onnx_int8.json` |

Bobot int8-nya sama. Browser dan Python memakai implementasi hitungan yang berbeda, sehingga dua teks yang skornya hampir seri bisa mendapat label lain.

## Isi folder
- `notebook/sentimen_indobert.ipynb`: EDA, baseline, fine-tuning, evaluasi.
- `data/`: dataset SmSA dan NusaX bahasa Indonesia, disalin tanpa perubahan dari sumbernya.
- `api/`: layanan FastAPI dan tesnya.
- `paper/`: sumber LaTeX, referensi, dan `main.pdf`.
- `results/`: semua angka hasil eksperimen dan prediksi data test.
- `deploy/`: demo, model card, dan skrip unggah ke Hugging Face.

Bobot model (498 MB) tidak disimpan di sini. Ambil dari repo modelnya di Hugging Face.

## Menjalankan API
Butuh Python 3.12. Contoh untuk PowerShell:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
hf download davuchrys/indobert-smsa-sentiment --local-dir models/indobert-smsa
uvicorn api.main:app --port 8010
```
Buka http://localhost:8010/docs untuk mencoba. Tes: `python -m pytest api`.

## Membangun ulang paper
Dari folder `paper/`: `python make_numbers.py`, `pdflatex main`, `bibtex main`, lalu `pdflatex main` dua kali.

## Demo di browser (Space statis, gratis tanpa syarat umur akun)
`deploy/space-static/` menjalankan model versi ONNX int8 (126 MB) langsung di browser pengunjung.

```
pip install onnx onnxruntime onnxscript
python deploy/export_onnx.py              # buat dan uji model ONNX, hasil uji di results/onnx_int8.json
python -m http.server 7862                # coba di http://localhost:7862/deploy/space-static/index.html
node deploy/test_browser.mjs              # opsional: ukur ulang skor di Chrome, petunjuk ada di dalam file
python deploy/deploy_static.py            # lihat rencana
python deploy/deploy_static.py --upload   # unggah, hasilnya PUBLIK
```

## Alternatif: Space Gradio + ZeroGPU
Demo di `deploy/space/` memakai Gradio + ZeroGPU. Akun gratis bisa punya maksimal 2 Space ZeroGPU, syaratnya email terverifikasi dan umur akun lebih dari 30 hari.

```
.venv\Scripts\activate
hf auth login
python deploy/deploy.py            # lihat rencananya dulu
python deploy/deploy.py --upload   # unggah, hasilnya PUBLIK
```

Mencoba demo secara lokal (PowerShell):
```
pip install gradio==6.33.0
$env:MODEL_ID = "models/indobert-smsa"
python deploy/space/app.py
```

## Lisensi dan sumber
Kode di repo ini berlisensi [MIT](LICENSE). Folder `data/` mengikuti lisensi sumber aslinya, lihat [data/README.md](data/README.md).

Dataset SmSA dan model dasar `indobenchmark/indobert-base-p1` berasal dari [IndoNLU](https://github.com/IndoNLP/indonlu) (Wilie dkk., 2020; Purwarianti dan Crisdayanti, 2019), berlisensi MIT.

Data NusaX (`data/nusax_ind_*.csv`) berasal dari [IndoNLP/nusax](https://github.com/IndoNLP/nusax) (Winata dkk., 2023), berlisensi CC BY-SA. Data ini hanya dipakai untuk mengecek tumpang tindih dengan SmSA.
