"""Fine-tune a cross-encoder to predict the rubric score (0-100) of a (JD, resume) pair.

Base model: cross-encoder/ms-marco-MiniLM-L-12-v2 (33M params; fast on CPU).
Input:  [CLS] compact JD [SEP] resume text (from the PDF) [SEP], max 512 tokens
Target: score / 100, trained with BCE-with-logits (a regression onto [0, 1]).
Model selection: best Spearman correlation on the val split (never gold/adversarial).

Usage: uv run python -m rozgar.train_ce --epochs 4
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .io_utils import read_jsonl
from .jd import jd_compact, parse_jd_record

DATA = Path("data")
BASE = "cross-encoder/ms-marco-MiniLM-L-12-v2"


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_pairs(path: Path) -> list[dict]:
    jds = {str(j["id"]): jd_compact(parse_jd_record(j)) for j in read_jsonl(DATA / "jds.jsonl")}
    res = {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "resumes" / "resumes_parsed.jsonl")}
    return [{"pair_id": r["pair_id"], "jd_id": r["jd_id"], "jd": jds[str(r["jd_id"])], "res": res[r["resume_id"]],
             "y": r["score"] / 100.0} for r in read_jsonl(path)]


def collate(tok, batch, max_len=512):
    jd, res, y = [b["jd"] for b in batch], [b["res"] for b in batch], [b["y"] for b in batch]
    enc = tok(list(jd), list(res), truncation="longest_first", max_length=max_len,
              padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor(y, dtype=torch.float)
    return enc


@torch.no_grad()
def predict(model, tok, jd_texts, res_texts, device, bs=32) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(jd_texts), bs):
        enc = tok(jd_texts[i:i + bs], res_texts[i:i + bs], truncation="longest_first", max_length=512,
                  padding=True, return_tensors="pt").to(device)
        out.append(model(**enc).logits.squeeze(-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_model(a, train, val, device, out: str | None):
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1, ignore_mismatched_sizes=True).to(device)
    dl = DataLoader(train, batch_size=a.bs, shuffle=True, collate_fn=lambda b: collate(tok, b))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = len(dl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, log, best_state = -2.0, [], None
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            y = batch.pop("labels")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        pv = predict(model, tok, [v["jd"] for v in val], [v["res"] for v in val], device)
        rho = float(spearmanr(pv, [v["y"] for v in val]).statistic)
        log.append({"epoch": ep + 1, "train_loss": tot / len(dl), "val_spearman": rho})
        print("   ", log[-1])
        if rho > best:
            best = rho
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if out:
        model.save_pretrained(out)
        tok.save_pretrained(out)
    return model, tok, best, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=3, help="out-of-fold CE scores on train for the fusion layer (0 = off)")
    ap.add_argument("--out", default="models/rozgar-ce")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N train pairs (smoke test)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = load_pairs(DATA / "pairs_train.jsonl")
    val = load_pairs(DATA / "pairs_val.jsonl")
    if a.limit:
        train, val = train[:a.limit], val[:max(20, a.limit // 4)]
    print(f"train {len(train)}  val {len(val)}  device {device}")
    t0 = time.time()
    oof = {}
    if a.folds:
        # folds are grouped by JD so a fold model never saw the JD it scores
        jd_ids = sorted({r["jd_id"] for r in train})
        random.Random(a.seed).shuffle(jd_ids)
        fold_of = {j: i % a.folds for i, j in enumerate(jd_ids)}
        for f in range(a.folds):
            tr = [r for r in train if fold_of[r["jd_id"]] != f]
            ho = [r for r in train if fold_of[r["jd_id"]] == f]
            print(f"fold {f + 1}/{a.folds}: train {len(tr)} held-out {len(ho)}")
            m, tok, _, _ = train_model(a, tr, val, device, None)
            for r, z in zip(ho, predict(m, tok, [r["jd"] for r in ho], [r["res"] for r in ho], device)):
                oof[r["pair_id"]] = float(z)
            del m
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).parent.joinpath("ce_oof_train.json").write_text(json.dumps(oof), encoding="utf-8")
    print("final model on all training pairs")
    _, _, best, log = train_model(a, train, val, device, a.out)
    info = {"base": a.base, "epochs": a.epochs, "lr": a.lr, "batch_size": a.bs, "seed": a.seed, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "oof_folds": a.folds,
            "train_pairs": len(train), "val_pairs": len(val), "best_val_spearman": best,
            "train_minutes_total": round((time.time() - t0) / 60, 2), "log": log}
    Path(a.out, "training_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("saved", a.out, info["train_minutes_total"], "min")


if __name__ == "__main__":
    main()
