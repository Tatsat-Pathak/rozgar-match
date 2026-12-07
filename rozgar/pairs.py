"""Splits, resume-JD pairing and programmatic (weak) labels.

Split is by GROUP: a JD or a resume belongs to exactly one of train / val / gold.
Gold and adversarial JDs and resumes never appear in any training pair.

Training labels come from the labelling rubric (LABELLING_GUIDE.md) applied to
the generator's ground truth for the resume side (true skills, months of work,
graduation year, degree, city) and the parsed JD requirements. Gold labels are
done by hand in label_tool.py.

Usage: uv run python -m rozgar.pairs
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .eligibility import check_all
from .io_utils import read_jsonl, write_jsonl
from .jd import parse_jd_record
from .resume import ResumeFacts, pdf_to_lines
from .skills import extract_jd_skills, is_soft
from .taxonomy import FAMILIES

DATA = Path("data")
SEED = 13
N_GOLD_JD, N_ADV_JD, N_VAL_JD = 11, 8, 20
N_GOLD_RES, N_VAL_RES = 60, 30


def infer_family(jd_skills: dict, title: str) -> str:
    best, best_s = "operations", -1.0
    t = title.lower()
    kw = {"frontend": ["frontend", "front end", "react", "ui developer", "web developer"],
          "backend": ["backend", "back end", "java developer", "python developer", "node"],
          "fullstack": ["full stack", "fullstack", "mern", "software"], "data_analyst": ["data analyst", "business analyst", "mis"],
          "data_science": ["machine learning", "ml ", "data scien", "ai ", "genai", "nlp"], "devops": ["devops", "cloud", "sre"],
          "mobile": ["android", "flutter", "ios", "mobile"], "qa": ["qa", "test", "quality"], "design": ["design", "ux"],
          "product": ["product"], "marketing": ["marketing", "seo", "social media"], "content": ["content", "writer", "copy"],
          "sales": ["sales", "business development", "bde"], "support": ["support", "customer"], "hr": ["hr", "talent", "recruit"],
          "finance": ["account", "finance"], "operations": ["operations", "supply"]}
    for fam, d in FAMILIES.items():
        s = 2 * sum(1 for x in d["core"] if x in jd_skills) + sum(1 for x in d["extra"] if x in jd_skills)
        s += 3 * any(k in t + " " for k in kw.get(fam, []))
        if s > best_s:
            best, best_s = fam, s
    return best


def truth_facts(meta: dict) -> ResumeFacts:
    """ResumeFacts from generator ground truth (no text parsing) -- used for weak labels only."""
    return ResumeFacts(lines=[], sections={}, ft_months=meta["ft_months"], intern_months=meta["intern_months"],
                       grad_year=meta["grad_year"], degrees=[meta["degree_canon"]], city=meta["city"],
                       relocate=meta["relocate"])


def weak_label(jd, jd_skills: dict, meta: dict) -> dict:
    """The rubric from LABELLING_GUIDE.md, applied to ground truth."""
    have = set(meta["skills"])  # truth: skills genuinely shown (keyword-dump-only skills are not in it)
    req = {s for s, p in jd_skills.items() if p == "required" and not is_soft(s)}
    nice = {s for s, p in jd_skills.items() if p == "good_to_have" and not is_soft(s)}
    if not req:
        req = {s for s, p in jd_skills.items() if p == "required"}
    cov_req = len(req & have) / len(req) if req else (1.0 if meta["family"] == jd.__dict__.get("_family") else 0.3)
    cov_nice = len(nice & have) / len(nice) if nice else cov_req
    elig = check_all(jd, truth_facts(meta))
    fails = [k for k, v in elig.items() if v["status"] == "fail"]
    unclear = [k for k, v in elig.items() if v["status"] == "unclear"]
    score = 100 * (0.8 * cov_req + 0.2 * cov_nice) - 5 * len(unclear)
    if fails:
        score = min(score, 20)
        verdict = "skip"
    elif cov_req >= 0.7 and "experience" not in unclear:
        verdict = "apply"
    elif cov_req >= 0.4:
        verdict = "tweak resume first"
    else:
        verdict = "skip"
    score = max(0, min(100, round(score)))
    # keep score and verdict consistent with the guide's bands
    if verdict == "apply":
        score = max(score, 70)
    elif verdict == "tweak resume first":
        score = min(max(score, 40), 69)
    else:
        score = min(score, 39)
    asked = set(jd_skills)
    return {"score": score, "verdict": verdict,
            "matched": sorted(asked & have), "missing": sorted(asked - have),
            "eligible": {k: v["status"] for k, v in elig.items()}}


def pick_resumes(rng, fam, jd_skills, pool, n_same, n_rel, n_rand):
    same = [r for r in pool if r["meta"]["family"] == fam]
    rel = [r for r in pool if r["meta"]["family"] != fam and len(set(r["meta"]["skills"]) & set(jd_skills)) >= 2]
    chosen = rng.sample(same, min(n_same, len(same))) + rng.sample(rel, min(n_rel, len(rel)))
    ids = {r["id"] for r in chosen}
    rest = [r for r in pool if r["id"] not in ids]
    chosen += rng.sample(rest, min(n_rand + n_same + n_rel - len(chosen), len(rest)))
    return chosen


def main():
    rng = random.Random(SEED)
    jds = read_jsonl(DATA / "jds.jsonl")
    resumes = read_jsonl(DATA / "resumes" / "resumes.jsonl")
    print(f"{len(jds)} JDs, {len(resumes)} resumes")

    # parse resume PDFs once (this is the text every model sees)
    for r in resumes:
        p = pdf_to_lines(r["pdf"])
        r["pdf_text"] = "\n".join(p.lines)
    parsed = {}
    for j in jds:
        pj = parse_jd_record(j)
        sk = extract_jd_skills(pj)
        pj._family = infer_family(sk, pj.title)
        parsed[j["id"]] = (pj, sk)

    # ---- group splits (gold JDs spread over families)
    ids = [j["id"] for j in jds]
    rng.shuffle(ids)
    by_fam: dict[str, list] = {}
    for i in ids:
        by_fam.setdefault(parsed[i][0]._family, []).append(i)
    gold_jd = []
    while len(gold_jd) < N_GOLD_JD and any(by_fam.values()):
        for fam in sorted(by_fam, key=lambda f: -len(by_fam[f])):
            if by_fam[fam] and len(gold_jd) < N_GOLD_JD:
                gold_jd.append(by_fam[fam].pop())
    rest = [i for i in ids if i not in gold_jd]
    adv_jd, val_jd, train_jd = rest[:N_ADV_JD], rest[N_ADV_JD:N_ADV_JD + N_VAL_JD], rest[N_ADV_JD + N_VAL_JD:]
    # near-duplicate JDs (same role re-posted) must not straddle held-out and training sides
    from .leakage import near_dup_clusters
    held = set(gold_jd) | set(adv_jd)
    dropped = []
    for cl in near_dup_clusters({j["id"]: j["text"] for j in jds}):
        if len(cl) > 1 and cl & held:
            for x in cl - held:
                dropped.append(x)
    val_jd = [i for i in val_jd if i not in dropped]
    train_jd = [i for i in train_jd if i not in dropped]
    if dropped:
        print(f"dropped {len(dropped)} training-side JDs that near-duplicate a held-out JD: {dropped}")
    rids = [r["id"] for r in resumes]
    rng.shuffle(rids)
    gold_res, val_res, train_res = rids[:N_GOLD_RES], rids[N_GOLD_RES:N_GOLD_RES + N_VAL_RES], rids[N_GOLD_RES + N_VAL_RES:]
    splits = {"jd": {"gold": gold_jd, "adversarial": adv_jd, "val": val_jd, "train": train_jd},
              "resume": {"gold": gold_res, "val": val_res, "train": train_res}, "seed": SEED,
              "dropped_near_duplicate_jds": dropped}
    (DATA / "splits.json").write_text(json.dumps(splits, indent=1))

    rmap = {r["id"]: r for r in resumes}
    jmap = {j["id"]: j for j in jds}

    def build(jd_ids, res_ids, per):
        pool = [rmap[i] for i in res_ids]
        rows = []
        for jid in jd_ids:
            pj, sk = parsed[jid]
            for r in pick_resumes(rng, pj._family, sk, pool, *per):
                lab = weak_label(pj, sk, r["meta"])
                rows.append({"pair_id": f"{jid}__{r['id']}", "jd_id": jid, "resume_id": r["id"],
                             "jd_family": pj._family, "resume_family": r["meta"]["family"],
                             "label_source": "rubric_on_generator_truth", **lab})
        return rows

    train = build(train_jd, train_res, (4, 2, 2))
    val = build(val_jd, val_res, (5, 3, 2))
    gold_cand = build(gold_jd, gold_res, (5, 3, 2))
    for r in gold_cand:  # suggestions shown in the label tool come from generator truth, never from the model
        r["suggested"] = {k: r.pop(k) for k in ("score", "verdict", "matched", "missing", "eligible")}
        r["label_source"] = "hand (pending)"
    write_jsonl(DATA / "pairs_train.jsonl", train)
    write_jsonl(DATA / "pairs_val.jsonl", val)
    write_jsonl(DATA / "gold_candidates.jsonl", gold_cand)
    write_jsonl(DATA / "resumes" / "resumes_parsed.jsonl",
                [{"id": r["id"], "pdf_text": r["pdf_text"]} for r in resumes])
    for name, rows in (("train", train), ("val", val)):
        print(name, len(rows), "pairs", Counter(r["verdict"] for r in rows))
    print("gold candidates", len(gold_cand))


if __name__ == "__main__":
    main()
