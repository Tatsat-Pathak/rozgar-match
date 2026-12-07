"""Evaluation metrics (all computed on hand-labelled gold / reviewed adversarial pairs).

Definitions (also in README):
- NDCG@5: for each gold JD, rank its ~10 resumes by predicted score. Relevance grade =
  round(gold_score / 25) in {0..4}, gain 2^rel - 1. Averaged over JDs.
- Verdict macro-F1 over {apply, tweak resume first, skip}.
- Missing-skills precision / recall: micro-averaged over pairs, on canonical skill names.
- Eligibility accuracy: exact pass/fail/unclear match, averaged over 4 fields x pairs.
- ECE (apply): 10 equal-width bins of P(apply) vs. gold verdict == apply.
- Hallucination rate: share of predicted "matched" items whose evidence is not a verbatim
  span of the resume text, or whose skill the gold label lists as missing.
- 95% CIs: cluster bootstrap over JDs (pairs of one JD are resampled together), 1000 draws.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .skills import canonicalize

VERDICTS = ["apply", "tweak resume first", "skip"]
FIELDS = ["experience", "batch", "degree", "location"]


def _canon_set(items) -> set:
    out = set()
    for x in items or []:
        name = x["skill"] if isinstance(x, dict) else x
        out.add(canonicalize(name) or str(name).strip().lower())
    return out


def ndcg_at_k(rows: list[tuple], k: int = 5) -> float:
    """rows: (jd_id, pred_score, gold_score)."""
    by = defaultdict(list)
    for j, p, g in rows:
        by[j].append((p, g))
    vals = []
    for items in by.values():
        rel = lambda g: 2 ** round(g / 25) - 1
        ranked = sorted(items, key=lambda x: -x[0])[:k]
        dcg = sum(rel(g) / np.log2(i + 2) for i, (_, g) in enumerate(ranked))
        ideal = sorted(items, key=lambda x: -x[1])[:k]
        idcg = sum(rel(g) / np.log2(i + 2) for i, (_, g) in enumerate(ideal))
        if idcg > 0:
            vals.append(dcg / idcg)
    return float(np.mean(vals)) if vals else float("nan")


def macro_f1(pred: list[str], gold: list[str]) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(gold, pred, labels=VERDICTS, average="macro", zero_division=0))


def missing_pr(pred_lists, gold_lists) -> tuple[float, float]:
    tp = fp = fn = 0
    for p, g in zip(pred_lists, gold_lists):
        P, G = _canon_set(p), _canon_set(g)
        tp += len(P & G)
        fp += len(P - G)
        fn += len(G - P)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return prec, rec


def elig_acc(pred, gold) -> float:
    ok = n = 0
    for p, g in zip(pred, gold):
        for f in FIELDS:
            gs = g[f]["status"] if isinstance(g[f], dict) else g[f]
            ps = p.get(f, {}).get("status") if isinstance(p.get(f), dict) else p.get(f)
            ok += int(ps == gs)
            n += 1
    return ok / n if n else float("nan")


def ece(p_apply, gold_verdicts, bins: int = 10) -> float:
    p = np.asarray(p_apply, float)
    y = np.array([1.0 if v == "apply" else 0.0 for v in gold_verdicts])
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def hallucination(pred_matched, gold_missing, resume_texts) -> float:
    bad = tot = 0
    for pm, gm, txt in zip(pred_matched, gold_missing, resume_texts):
        G = _canon_set(gm)
        T = _norm(txt)
        for x in pm or []:
            tot += 1
            skill = canonicalize(x["skill"]) or x["skill"].lower()
            ev = _norm(x.get("evidence", ""))
            if not ev or ev not in T or skill in G:
                bad += 1
    return bad / tot if tot else float("nan")


def all_metrics(rows: list[dict]) -> dict:
    """rows: dicts with jd_id, gold (label dict), pred (prediction dict), resume_text."""
    m = {}
    m["n_pairs"] = len(rows)
    m["n_jds"] = len({r["jd_id"] for r in rows})
    m["ndcg@5"] = ndcg_at_k([(r["jd_id"], r["pred"]["score"], r["gold"]["score"]) for r in rows])
    m["verdict_macro_f1"] = macro_f1([r["pred"]["verdict"] for r in rows], [r["gold"]["verdict"] for r in rows])
    m["verdict_acc"] = float(np.mean([r["pred"]["verdict"] == r["gold"]["verdict"] for r in rows]))
    has_sk = all(r["pred"].get("missing") is not None for r in rows)
    if has_sk:
        p, rc = missing_pr([r["pred"]["missing"] for r in rows], [r["gold"]["missing"] for r in rows])
        m["missing_precision"], m["missing_recall"] = p, rc
        m["hallucination_rate"] = hallucination([r["pred"]["matched"] for r in rows],
                                                [r["gold"]["missing"] for r in rows],
                                                [r["resume_text"] for r in rows])
    if all(r["pred"].get("eligible") for r in rows):
        m["eligibility_acc"] = elig_acc([r["pred"]["eligible"] for r in rows], [r["gold"]["eligible"] for r in rows])
    if all(r["pred"].get("p_apply") is not None for r in rows):
        m["ece_apply"] = ece([r["pred"]["p_apply"] for r in rows], [r["gold"]["verdict"] for r in rows])
    return m


def bootstrap(rows: list[dict], n: int = 1000, seed: int = 0) -> dict:
    """95% CI per metric, resampling whole JDs."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["jd_id"]].append(r)
    keys = list(by)
    draws = defaultdict(list)
    for _ in range(n):
        # resampled copies of the same JD get distinct ids so NDCG treats them as separate queries
        sample = [{**r, "jd_id": f"{k}#{i}"} for i, k in enumerate(rng.choice(keys, size=len(keys), replace=True))
                  for r in by[k]]
        for metric, v in all_metrics(sample).items():
            if isinstance(v, float) and not np.isnan(v):
                draws[metric].append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}
