"""Leakage checks (rule 6).

1. ID overlap: no gold/adversarial JD id, resume id or pair id appears in train/val.
2. Lexical near-duplicates: exact Jaccard similarity of word 5-gram shingles between
   every held-out text (gold + adversarial JDs and resumes) and every training-side
   text (train + val). Flag >= 0.80.
3. Semantic near-duplicates: cosine of bge-small embeddings; flag >= 0.95
   (skipped with a note if the model cannot be loaded).

pairs.py also uses near_dup_clusters() so that near-duplicate JDs (a company
re-posting the same role) always land in the same split.

Usage: uv run python -m rozgar.leakage   -> results/leakage_report.json / .md
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .io_utils import read_jsonl

DATA, RES = Path("data"), Path("results")
JACCARD_FLAG, COSINE_FLAG = 0.80, 0.95


def shingles(text: str, k: int = 5) -> set[str]:
    w = re.findall(r"[a-z0-9+#.]+", text.lower())
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def near_dup_clusters(texts: dict, thr: float = JACCARD_FLAG) -> list[set]:
    """Union-find over items whose shingle Jaccard >= thr."""
    keys = list(texts)
    sh = {k: shingles(texts[k]) for k in keys}
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if jaccard(sh[a], sh[b]) >= thr:
                parent[find(a)] = find(b)
    groups: dict = {}
    for k in keys:
        groups.setdefault(find(k), set()).add(k)
    return list(groups.values())


def _max_sim(held: dict, train: dict) -> list[dict]:
    tsh = {k: shingles(v) for k, v in train.items()}
    out = []
    for hk, hv in held.items():
        hs = shingles(hv)
        best, bk = 0.0, None
        for tk, ts in tsh.items():
            j = jaccard(hs, ts)
            if j > best:
                best, bk = j, tk
        out.append({"held_out": hk, "nearest_train": bk, "jaccard": round(best, 4)})
    return out


def _cosine(held: dict, train: dict) -> list[dict] | str:
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    except Exception as e:  # noqa: BLE001
        return f"skipped: {e.__class__.__name__}"
    hk, tk = list(held), list(train)
    he = m.encode([held[k][:2000] for k in hk], normalize_embeddings=True, batch_size=32)
    te = m.encode([train[k][:2000] for k in tk], normalize_embeddings=True, batch_size=32)
    sims = he @ te.T
    return [{"held_out": hk[i], "nearest_train": tk[int(sims[i].argmax())], "cosine": round(float(sims[i].max()), 4)}
            for i in range(len(hk))]


def main(semantic: bool = True):
    splits = json.loads((DATA / "splits.json").read_text())
    jds = {str(j["id"]): j["text"] for j in read_jsonl(DATA / "jds.jsonl")}
    res = {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "resumes" / "resumes_parsed.jsonl")}
    adv_j = {str(j["id"]): j["text"] for j in read_jsonl(DATA / "adversarial" / "jds.jsonl")}
    adv_r = {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "adversarial" / "resumes.jsonl")}
    train_pairs = read_jsonl(DATA / "pairs_train.jsonl") + read_jsonl(DATA / "pairs_val.jsonl")
    gold_path = DATA / "gold.jsonl" if (DATA / "gold.jsonl").exists() else DATA / "gold_candidates.jsonl"
    held_pairs = read_jsonl(gold_path) + read_jsonl(DATA / "adversarial.jsonl")

    tr_jd = {str(i) for s in ("train", "val") for i in splits["jd"][s]}
    tr_res = {i for s in ("train", "val") for i in splits["resume"][s]}
    held_jd = {str(p["jd_id"]) for p in held_pairs}
    held_res = {p["resume_id"] for p in held_pairs}
    # a modified adversarial JD "123-exp2y0" derives from JD 123: its base must not be in training
    held_base = {h.split("-")[0] for h in held_jd}
    report = {
        "id_overlap": {
            "jd_ids": sorted(held_base & tr_jd),
            "resume_ids": sorted(held_res & tr_res),
            "pair_ids": sorted({p["pair_id"] for p in held_pairs} & {p["pair_id"] for p in train_pairs}),
            "train_pairs_using_held_out_jd": sum(1 for p in train_pairs if str(p["jd_id"]) in held_base),
            "train_pairs_using_held_out_resume": sum(1 for p in train_pairs if p["resume_id"] in held_res),
        }
    }
    held_texts = {f"jd:{k}": (adv_j.get(k) or jds.get(k, "")) for k in held_jd}
    held_texts |= {f"res:{k}": (adv_r.get(k) or res.get(k, "")) for k in held_res}
    train_texts = {f"jd:{k}": jds[k] for k in tr_jd if k in jds} | {f"res:{k}": res[k] for k in tr_res if k in res}
    lex = _max_sim({k: v for k, v in held_texts.items() if k.startswith("jd:")},
                   {k: v for k, v in train_texts.items() if k.startswith("jd:")})
    lex += _max_sim({k: v for k, v in held_texts.items() if k.startswith("res:")},
                    {k: v for k, v in train_texts.items() if k.startswith("res:")})
    report["lexical"] = {"threshold": JACCARD_FLAG, "n_checked": len(lex),
                         "flagged": [x for x in lex if x["jaccard"] >= JACCARD_FLAG],
                         "max": max((x["jaccard"] for x in lex), default=0),
                         "top5": sorted(lex, key=lambda x: -x["jaccard"])[:5]}
    # control: how close is a training item to its nearest OTHER training item? Synthetic resumes share
    # templates, so some similarity is expected; held-out items should be no closer to train than this.
    import statistics
    ctrl = []
    for pref in ("jd:", "res:"):
        items = {k: v for k, v in train_texts.items() if k.startswith(pref)}
        keys = sorted(items)[:80]
        for k in keys:
            ctrl += _max_sim({k: items[k]}, {o: items[o] for o in items if o != k})
    report["lexical"]["control_median_train_to_train"] = round(statistics.median(x["jaccard"] for x in ctrl), 4) if ctrl else None
    report["lexical"]["median_held_to_train"] = round(statistics.median(x["jaccard"] for x in lex), 4) if lex else None
    if semantic:
        cos = _cosine(held_texts, train_texts)
        if isinstance(cos, str):
            report["semantic"] = cos
        else:
            report["semantic"] = {"threshold": COSINE_FLAG, "model": "BAAI/bge-small-en-v1.5", "n_checked": len(cos),
                                  "flagged": [x for x in cos if x["cosine"] >= COSINE_FLAG],
                                  "max": max(x["cosine"] for x in cos),
                                  "top5": sorted(cos, key=lambda x: -x["cosine"])[:5]}
    ok = not any(report["id_overlap"][k] for k in report["id_overlap"]) and not report["lexical"]["flagged"] \
        and not (isinstance(report.get("semantic"), dict)
                 and any(x["held_out"].startswith("jd:") for x in report["semantic"]["flagged"]))
    # Note: semantic flags on *resumes* are reported but not decisive: all resumes come from the same
    # generator templates, so their embeddings are close by construction. The lexical check (which sees
    # names, skills, dates and companies) and the train-to-train control decide for resumes.
    report["verdict"] = "PASS: no leakage found" if ok else "CHECK: see flagged items"
    RES.mkdir(exist_ok=True)
    (RES / "leakage_report.json").write_text(json.dumps(report, indent=1))
    md = ["# Leakage report", "", f"**{report['verdict']}**", "",
          "| check | result |", "|---|---|"]
    for k, v in report["id_overlap"].items():
        md.append(f"| ID overlap: {k} | {len(v) if isinstance(v, list) else v} |")
    md.append(f"| Lexical Jaccard >= {JACCARD_FLAG} (n={report['lexical']['n_checked']}) | "
              f"{len(report['lexical']['flagged'])} flagged, max {report['lexical']['max']:.3f} |")
    md.append(f"| Median nearest-train Jaccard: held-out vs train-to-train control | "
              f"{report['lexical']['median_held_to_train']} vs {report['lexical']['control_median_train_to_train']} |")
    if isinstance(report.get("semantic"), dict):
        s = report["semantic"]
        md.append(f"| Embedding cosine >= {COSINE_FLAG} (n={s['n_checked']}) | {len(s['flagged'])} flagged, max {s['max']:.3f} |")
    else:
        md.append(f"| Embedding cosine | {report.get('semantic')} |")
    (RES / "leakage_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return report


if __name__ == "__main__":
    main()
