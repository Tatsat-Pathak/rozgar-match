"""Push the demo to a Hugging Face Space and the model to a HF model repo.

  huggingface-cli login            # once, with a write token
  uv run python deploy_space.py --user <your-hf-username>

Creates/updates:
  model repo  <user>/rozgar-match-model   (models/rozgar-ce + models/fusion.json) -- used by `reproduce`
  space       <user>/rozgar-match         (app.py + rozgar/ + model files, Gradio SDK, CPU basic)
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--repo-url", default="(add your GitHub URL)")
a = ap.parse_args()
api = HfApi()

model_repo = f"{a.user}/rozgar-match-model"
api.create_repo(model_repo, repo_type="model", exist_ok=True)
api.upload_folder(folder_path="models", repo_id=model_repo, repo_type="model",
                  allow_patterns=["rozgar-ce/*", "fusion.json"])
print("model ->", f"https://huggingface.co/{model_repo}")

build = Path("space_build")
shutil.rmtree(build, ignore_errors=True)
(build / "models").mkdir(parents=True)
shutil.copytree("rozgar", build / "rozgar", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree("models/rozgar-ce", build / "models" / "rozgar-ce")
shutil.copy("models/fusion.json", build / "models" / "fusion.json")
shutil.copy("app.py", build / "app.py")
shutil.copy("requirements.txt", build / "requirements.txt")
(build / "README.md").write_text(f"""---
title: Rozgar Match
emoji: 🧭
colorFrom: indigo
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---
Rozgar Match: upload a resume PDF, paste a JD, get a JSON verdict with evidence.
Code, evaluation, model card and data card: {a.repo_url}
""", encoding = "utf-8")
space = f"{a.user}/rozgar-match"
api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=str(build), repo_id=space, repo_type="space")
print("space ->", f"https://huggingface.co/spaces/{space}")
print("API  ->", f"https://{a.user}-rozgar-match.hf.space")
