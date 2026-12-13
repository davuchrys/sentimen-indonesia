"""Buat versi ONNX int8 dari model untuk demo di browser, lalu uji ulang di data validasi dan test.

  pip install onnx onnxruntime onnxscript
  python deploy/export_onnx.py

Hasil: models/indobert-smsa-onnx/ dan results/onnx_int8.json
"""
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, f1_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "models" / "indobert-smsa", ROOT / "models" / "indobert-smsa-onnx"
LABELS = ["positive", "neutral", "negative"]
NAMES = ["input_ids", "attention_mask", "token_type_ids"]

tok = AutoTokenizer.from_pretrained(SRC)
model = AutoModelForSequenceClassification.from_pretrained(SRC, attn_implementation="eager").float().eval()
T = json.loads((SRC / "temperature.json").read_text())["temperature"]


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def load(split):
    with open(ROOT / "data" / f"smsa_{split}.tsv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if r]
    return [r[0] for r in rows], np.array([LABELS.index(r[1]) for r in rows])


def encode(text):
    return tok(text, truncation=True, max_length=128, return_tensors="pt")


def torch_logits(texts):
    with torch.no_grad():
        return np.array([model(**encode(t)).logits[0].numpy() for t in texts])


def onnx_logits(path, texts):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.array([s.run(None, {n: encode(t)[n].numpy() for n in NAMES})[0][0] for t in texts])


def softmax(z):
    e = np.exp(z / T - (z / T).max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def score(z, y, ref):
    p = z.argmax(1)
    return {
        "macro_f1": f1_score(y, p, average="macro"),
        "accuracy": accuracy_score(y, p),
        "neutral_recall": recall_score(y, p, labels=[1], average="macro"),
        "label_changed": int((p != ref.argmax(1)).sum()),
        "mean_abs_prob_diff": float(np.abs(softmax(z) - softmax(ref)).max(1).mean()),
        "n": len(y),
    }


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    tmp = Path(tmp)
    fp32 = tmp / "fp32.onnx"
    enc = encode("Pelayanannya cepat banget, mantap!")
    torch.onnx.export(
        Wrapper(model).eval(), tuple(enc[n] for n in NAMES), str(fp32), input_names=NAMES, output_names=["logits"],
        dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in NAMES}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    assert not model.training  # dropout harus mati saat model dipakai sebagai pembanding
    (OUT / "onnx").mkdir(parents=True, exist_ok=True)
    int8 = OUT / "onnx" / "model_quantized.onnx"
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                     op_types_to_quantize=["MatMul", "Gather", "Gemm"])
    onnx.checker.check_model(str(int8))

    sample = load("valid")[0][:20]
    assert np.abs(torch_logits(sample) - onnx_logits(fp32, sample)).max() < 1e-3, "ekspor ONNX tidak sama dengan PyTorch"

    report = {"size_mb": int8.stat().st_size / 1e6}
    for split in ["valid", "test"]:
        x, y = load(split)
        ref = torch_logits(x)
        report[split] = {"pytorch": score(ref, y, ref), "int8": score(onnx_logits(int8, x), y, ref)}
        if split == "test":
            report[split]["onnx_fp32"] = score(onnx_logits(fp32, x), y, ref)

for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "temperature.json"]:
    shutil.copy(SRC / f, OUT / f)
(ROOT / "results" / "onnx_int8.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
