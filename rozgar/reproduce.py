"""ONE command that reproduces the reported numbers.

  uv run python -m rozgar.reproduce                 # evaluate the released model on the committed data
  uv run python -m rozgar.reproduce --from-scratch  # regenerate data splits, retrain, then evaluate

Default path (CPU is fine, ~5-10 min):
  1. checks data files against data/MANIFEST.sha256
  2. downloads the released model from the HF Hub if models/ is empty
  3. re-runs the leakage check
  4. runs our model + TF-IDF + embedding baselines on gold and adversarial;
     the zero-shot LLM baseline is read from its cached predictions (results/preds/llm_*.jsonl)
     because it needs a GPU and ~30 min. Add --run-llm to regenerate it.
  5. writes results/results.md and the README table.

--from-scratch re-generates resumes, pairs and adversarial set from fixed seeds (the hand labels in
data/gold.jsonl and data/adversarial_reviewed.jsonl are kept and joined by pair_id), retrains the
cross-encoder (GPU recommended) and the fusion layer. GPU non-determinism can move numbers slightly.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HF_MODEL_REPO = os.environ.get("ROZGAR_HF_MODEL", "TatsatPathak/rozgar-match-model")
MANIFEST = Path("data/MANIFEST.sha256")


def sh(*args):
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_manifest():
    files = sorted(p for p in Path("data").rglob("*") if p.is_file() and p.suffix in (".jsonl", ".json")
                   and p.name != MANIFEST.name)
    MANIFEST.write_text("".join(f"{sha(p)}  {p.as_posix()}\n" for p in files))
    print(f"wrote {MANIFEST} ({len(files)} files)")


def check_manifest() -> bool:
    if not MANIFEST.exists():
        print("no manifest; skipping data check")
        return True
    bad = []
    for line in MANIFEST.read_text().splitlines():
        h, p = line.split("  ", 1)
        if not Path(p).exists() or sha(Path(p)) != h:
            bad.append(p)
    print("data check:", "OK" if not bad else f"CHANGED/MISSING: {bad}")
    return not bad


def ensure_model():
    if Path("models/rozgar-ce/config.json").exists() and Path("models/fusion.json").exists():
        return
    from huggingface_hub import snapshot_download
    print("downloading model from", HF_MODEL_REPO)
    snapshot_download(HF_MODEL_REPO, local_dir="models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--run-llm", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    a = ap.parse_args()
    if a.write_manifest:
        write_manifest()
        return
    if a.from_scratch:
        sh("-m", "rozgar.gen_resumes", "--n", "260", "--seed", "7")
        sh("-m", "rozgar.pairs")
        sh("-m", "rozgar.adversarial")
        sh("-m", "rozgar.train_ce", "--epochs", "8") # same settings as the released model (models/rozgar-ce/training_info.json)
        sh("-m", "rozgar.predict", "fit")
    else:
        check_manifest()
        ensure_model()
    sh("-m", "rozgar.leakage")
    sh("-m", "rozgar.evaluate", *(["--run-llm"] if a.run_llm else []))


if __name__ == "__main__":
    main()
