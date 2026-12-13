"""Unggah demo versi browser (Space statis, gratis) ke Hugging Face.

  python deploy/deploy_static.py            # hanya menampilkan rencana, tidak mengunggah apa pun
  python deploy/deploy_static.py --upload   # unggah, hasilnya PUBLIK

Jalankan deploy/export_onnx.py lebih dulu. Repo modelnya harus sudah ada (lihat deploy.py).
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
ONNX = ROOT / "models" / "indobert-smsa-onnx" / "onnx" / "model_quantized.onnx"
SPACE_DIR = ROOT / "deploy" / "space-static"
SPACE_FILES = ["index.html", "README.md"]
MODEL_ID, SPACE_ID = "davuchrys/indobert-smsa-sentiment", "davuchrys/sentimen-bahasa-indonesia"

ap = argparse.ArgumentParser()
ap.add_argument("--upload", action="store_true", help="benar-benar mengunggah")
args = ap.parse_args()

missing = [str(f) for f in [ONNX, *(SPACE_DIR / f for f in SPACE_FILES)] if not f.exists()]
if missing:
    raise SystemExit(f"File belum ada: {missing}")

print(f"Tambahan di repo model (publik): https://huggingface.co/{MODEL_ID}")
print(f"   onnx/{ONNX.name}  {ONNX.stat().st_size / 1e6:.1f} MB")
print(f"Space statis (publik): https://huggingface.co/spaces/{SPACE_ID}")
for f in SPACE_FILES:
    print(f"   {f}")
if not args.upload:
    raise SystemExit("\nBelum ada yang diunggah. Tambahkan --upload kalau sudah yakin.")

api = HfApi()
api.upload_file(repo_id=MODEL_ID, path_or_fileobj=ONNX, path_in_repo=f"onnx/{ONNX.name}",
                commit_message="Add int8 ONNX version for in-browser inference")
api.create_repo(SPACE_ID, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(repo_id=SPACE_ID, repo_type="space", folder_path=SPACE_DIR, allow_patterns=SPACE_FILES)
print(f"\nSelesai: https://huggingface.co/spaces/{SPACE_ID}")
