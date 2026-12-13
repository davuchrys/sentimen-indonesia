"""Unggah model dan demo ke Hugging Face.

  python deploy/deploy.py            # hanya menampilkan rencana, tidak mengunggah apa pun
  python deploy/deploy.py --upload   # membuat repo PUBLIK lalu mengunggah

Login dulu dengan: hf auth login (token berizin "write").
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi, SpaceHardware

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR, SPACE_DIR, CARD = ROOT / "models" / "indobert-smsa", ROOT / "deploy" / "space", ROOT / "deploy" / "model_card.md"
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "temperature.json"]
SPACE_FILES = ["app.py", "requirements.txt", "README.md"]

ap = argparse.ArgumentParser()
ap.add_argument("--upload", action="store_true", help="benar-benar mengunggah")
ap.add_argument("--model-name", default="indobert-smsa-sentiment")
ap.add_argument("--space-name", default="sentimen-bahasa-indonesia")
args = ap.parse_args()

files = [MODEL_DIR / f for f in MODEL_FILES] + [SPACE_DIR / f for f in SPACE_FILES] + [CARD]
missing = [str(f) for f in files if not f.exists()]
if missing:
    raise SystemExit(f"File belum ada: {missing}")

api = HfApi()
try:
    user = api.whoami()["name"]
except Exception:
    if args.upload:
        raise SystemExit("Belum login. Jalankan: hf auth login")
    user = "<username>"
model_id, space_id = f"{user}/{args.model_name}", f"{user}/{args.space_name}"

print(f"Model (publik): https://huggingface.co/{model_id}")
for f in MODEL_FILES:
    print(f"   {f:24} {(MODEL_DIR / f).stat().st_size / 1e6:8.1f} MB")
print(f"Space (publik): https://huggingface.co/spaces/{space_id}")
for f in SPACE_FILES:
    print(f"   {f}")
if not args.upload:
    raise SystemExit("\nBelum ada yang diunggah. Tambahkan --upload kalau sudah yakin.")

api.create_repo(model_id, exist_ok=True)
api.upload_folder(repo_id=model_id, folder_path=MODEL_DIR, allow_patterns=MODEL_FILES)
api.upload_file(repo_id=model_id, path_or_fileobj=CARD, path_in_repo="README.md")
api.create_repo(space_id, repo_type="space", space_sdk="gradio", space_hardware=SpaceHardware.ZERO_A10G, exist_ok=True,
                space_variables=[{"key": "MODEL_ID", "value": model_id}])
api.add_space_variable(space_id, "MODEL_ID", model_id)
api.upload_folder(repo_id=space_id, repo_type="space", folder_path=SPACE_DIR, allow_patterns=SPACE_FILES)
print(f"\nSelesai. Tunggu beberapa menit sampai Space selesai dibangun:\nhttps://huggingface.co/spaces/{space_id}")
