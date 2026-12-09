"""List our model's worst gold-set mistakes, for FAILURES.md.

Ranks by (a) wrong verdict with the highest confidence, then (b) largest |score - gold score|.
Usage: uv run python tools/worst_cases.py [--n 10]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from the repo root: rozgar/ is importable
from rozgar.io_utils import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--set", default="gold")
a = ap.parse_args()
gold = {g["pair_id"]: g for g in read_jsonl("data/gold.jsonl" if a.set == "gold" else "data/adversarial_reviewed.jsonl")}
preds = read_jsonl(f"results/preds/rozgar_match_{a.set}.jsonl")
rows = []
for p in preds:
    g = gold.get(p["pair_id"])
    if not g:
        continue
    wrong = p["verdict"] != g["verdict"]
    conf = p["confidence"][p["verdict"]]
    halluc = [m["skill"] for m in p["matched"] if m["skill"] in g["missing"]]
    miss_fp = sorted(set(p["missing"]) - set(g["missing"]))
    miss_fn = sorted(set(g["missing"]) - set(p["missing"]))
    el_wrong = {k: (v["status"], g["eligible"][k]) for k, v in p["eligible"].items()
                if v["status"] != (g["eligible"][k]["status"] if isinstance(g["eligible"][k], dict) else g["eligible"][k])}
    rows.append((wrong, conf if wrong else 0, abs(p["score"] - g["score"]), p, g, halluc, miss_fp, miss_fn, el_wrong))
rows.sort(key=lambda r: (not r[0], -r[1], -r[2]))
for wrong, conf, d, p, g, h, fp, fn, el in rows[:a.n]:
    print(f"== {p['pair_id']}  gold {g['verdict']} ({g['score']})  pred {p['verdict']} ({p['score']}, conf {p['confidence'][p['verdict']]:.2f})")
    print(f"   why: {p['why']}")
    if el: print(f"   eligibility pred vs gold: {el}")
    if h: print(f"   matched but gold says missing: {h}")
    if fp: print(f"   predicted missing, gold says present: {fp}")
    if fn: print(f"   gold missing, not predicted: {fn}")
    if g.get("notes"): print(f"   your note: {g['notes']}")
    if p.get("warnings"): print(f"   warnings: {p['warnings']}")
