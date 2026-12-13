"""Demo sentimen bahasa Indonesia untuk Hugging Face Spaces (ZeroGPU) dan lokal."""
import json
import os
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    import spaces  # tersedia di Hugging Face Spaces
    gpu = spaces.GPU(duration=10)
except ImportError:  # lokal: jalankan fungsi apa adanya
    gpu = lambda f: f

MODEL_ID = os.environ["MODEL_ID"]  # diisi otomatis oleh deploy.py
LABELS_ID = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
MAX_CHARS = 5000

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).float().eval()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model.to(DEVICE)

temp_file = Path(MODEL_ID) / "temperature.json"
if not temp_file.exists():
    temp_file = Path(hf_hub_download(MODEL_ID, "temperature.json"))
TEMPERATURE = json.loads(temp_file.read_text())["temperature"]


@gpu
def infer(text: str) -> list[float]:
    enc = tok(text, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        return (model(**enc).logits[0] / TEMPERATURE).softmax(-1).tolist()


def predict(text: str) -> dict[str, float]:
    text = (text or "").strip()
    if not text:
        raise gr.Error("Tulis dulu kalimatnya.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Teks terlalu panjang (maksimal {MAX_CHARS} karakter).")
    return {LABELS_ID[model.config.id2label[i]]: p for i, p in enumerate(infer(text))}


with gr.Blocks(title="Sentimen Bahasa Indonesia") as demo:
    gr.Markdown(
        "# Sentimen Bahasa Indonesia\n"
        "Tulis ulasan atau komentar, lalu model IndoBERT menebak sentimennya: positif, netral, atau negatif."
    )
    with gr.Row():
        with gr.Column():
            box = gr.Textbox(label="Kalimat", lines=4, placeholder="Contoh: Udah nunggu 2 jam, makanannya dingin.")
            btn = gr.Button("Cek sentimen", variant="primary")
        out = gr.Label(label="Hasil")
    gr.Examples(
        ["Pelayanannya cepat banget, mantap!", "Udah nunggu 2 jam, makanannya dingin.", "Tokonya buka jam 9 pagi.",
         "Nggak jelek kok", "Tempatnya bagus tapi pelayanannya mengecewakan"],
        inputs=box,
        label="Contoh",
    )
    gr.Markdown(
        "Model ini mendapat macro-F1 88,9% pada data test SmSA (500 kalimat). Kelas netral paling sering keliru, "
        "terutama untuk berita sedih atau fakta yang memakai kata *tidak*. Teks di atas 128 potongan kata akan dipotong."
    )
    btn.click(predict, box, out, api_name="predict")
    box.submit(predict, box, out, api_name=False)

if __name__ == "__main__":
    demo.launch()
