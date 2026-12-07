"""Resume-JD pairs and rule-based (rubric) labels.

Inputs:  data/jds.jsonl, data/splits_jd.json (frozen JD split), data/resumes/resumes.jsonl
Outputs: data/splits_resume.json          which resume belongs to gold / val / train
         data/resumes/resumes_parsed.jsonl  text read from every resume PDF (what the models see)
         data/pairs_train.jsonl, data/pairs_val.jsonl   rubric-labelled pairs
         data/gold_candidates.jsonl (+ _readable.json)  gold pairs to label BY HAND (suggestions inside)
         data/pairs_report.json             label distribution per split

Group split: every resume was made for exactly one of gold / val / train (meta.split, set by
gen_resumes.py) and is paired only with JDs of that split, so no resume and no JD is shared between
training and testing.

Labels for train/val come from LABELLING_GUIDE.md applied to the generator's ground truth: the
skills each resume really shows (skill-list skills + long-tail tools), months of work, graduation
year, degree and city -- never to the text the model reads. Gold labels are made by hand
(label_tool.py); the rubric only pre-fills suggestions there.

Usage: uv run python -m rozgar.pairs
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .eligibility import check_all
from .io_utils import read_jsonl, write_jsonl
from .jd import parse_jd_record
from .resume import ResumeFacts, pdf_to_lines
from .skills import extract_jd_skills, is_soft
from .taxonomy import FAMILIES

DATA = Path("data")
SEED = 13
PER_JD = {"gold": (5, 3, 2), "val": (5, 3, 2), "train": (3, 2, 1)}   # (same family, related, random)


def infer_family(jd_skills: dict, title: str) -> str:
    """Role family of a JD: overlap with each family's skill pool, plus title keywords."""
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


BACHELOR_CANON = {"B.Tech": "B.Tech/B.E.", "B.E.": "B.Tech/B.E.", "BCA": "BCA", "B.Sc": "B.Sc", "BBA": "BBA",
                  "B.Com": "B.Com", "BA": "BA"}


def truth_facts(meta: dict) -> ResumeFacts:
    """ResumeFacts from generator ground truth (no text parsing) -- used for rubric labels only.
    A master's resume also lists its bachelor's degree, so both count."""
    degrees = [meta["degree_canon"]]
    bach = (meta.get("rich") or {}).get("bachelor")
    if bach:
        degrees.append(BACHELOR_CANON[bach["degree"]])
    return ResumeFacts(lines=[], sections={}, ft_months=meta["ft_months"], intern_months=meta["intern_months"],
                       grad_year=meta["grad_year"], degrees=degrees, city=meta["city"],
                       relocate=meta["relocate"])


def truth_skills(meta: dict) -> set[str]:
    """Every skill the resume really shows, lower-cased: skill-list skills + long-tail tools (as the JD wrote them)."""
    return {s.lower() for s in meta["skills"]} | {s.lower() for s in meta.get("longtail", [])}


# verdict cut-offs on required-skill coverage (LABELLING_GUIDE.md): apply >= APPLY_AT, tweak >= TWEAK_AT
APPLY_AT, TWEAK_AT = 0.6, 0.35
WHAT_IF = [(0.7, 0.4), (0.6, 0.35), (0.5, 0.25)]   # printed side by side to choose the cut-offs


def verdict_for(cov_req: float, fails: list, unclear: list, apply_at: float = None, tweak_at: float = None) -> str:
    apply_at = APPLY_AT if apply_at is None else apply_at
    tweak_at = TWEAK_AT if tweak_at is None else tweak_at
    if fails:
        return "skip"
    if cov_req >= apply_at and "experience" not in unclear:
        return "apply"
    return "tweak resume first" if cov_req >= tweak_at else "skip"


def weak_label(jd, jd_skills: dict, meta: dict, jd_family: str | None = None) -> dict:
    """The rubric from LABELLING_GUIDE.md, applied to ground truth."""
    have = truth_skills(meta)
    shows = lambda s: s.lower() in have
    req = [s for s, p in jd_skills.items() if p == "required" and not is_soft(s)] or \
          [s for s, p in jd_skills.items() if p == "required"]
    nice = [s for s, p in jd_skills.items() if p == "good_to_have" and not is_soft(s)]
    if req:
        cov_req = sum(map(shows, req)) / len(req)
    else:  # JD names no skills we can see: fall back to "same kind of role?"
        cov_req = 1.0 if jd_family and meta["family"] == jd_family else 0.3
    cov_nice = sum(map(shows, nice)) / len(nice) if nice else cov_req
    elig = check_all(jd, truth_facts(meta))
    fails = [k for k, v in elig.items() if v["status"] == "fail"]
    unclear = [k for k, v in elig.items() if v["status"] == "unclear"]
    score = 100 * (0.8 * cov_req + 0.2 * cov_nice) - 5 * len(unclear)
    verdict = verdict_for(cov_req, fails, unclear)
    score = max(0, min(100, round(score)))
    band = {"apply": (70, 100), "tweak resume first": (40, 69), "skip": (0, 39 if not fails else 20)}[verdict]
    score = min(max(score, band[0]), band[1])   # score always inside its verdict's band
    return {"score": score, "verdict": verdict,
            "matched": sorted(s for s in jd_skills if shows(s)),
            "missing": sorted(s for s in jd_skills if not shows(s)),
            "eligible": {k: v["status"] for k, v in elig.items()},
            "coverage_required": round(cov_req, 3),
            "_what_if": [verdict_for(cov_req, fails, unclear, a, t) for a, t in WHAT_IF]}


def meets_experience(jd, meta: dict) -> bool:
    lo = jd.exp_min_months or 0
    return meta["ft_months"] >= lo if lo >= 12 else meta["ft_months"] < 36


def pick_resumes(rng, jd, fam, jd_skills, pool, uses, n_same, n_rel, n_rand, jd_id=None):
    """Same-family, related (shares >= 2 JD skills) and random resumes, preferring less-used ones.
    Same-family picks also favour resumes that share skills with the JD and meet its experience
    requirement, so every JD gets some real contenders as well as near-misses."""
    jd_lower = {s.lower() for s in jd_skills}
    overlap = lambda r: len(truth_skills(r["meta"]) & jd_lower)

    def take(cands, k, by_overlap=False):
        chosen = []
        cands = list(cands)
        for _ in range(min(k, len(cands))):
            # prefer less-used resumes; for same-family picks also prefer resumes that share skills with the JD
            w = [(1 + overlap(r)) * (3 if meets_experience(jd, r["meta"]) else 1) / (1 + uses[r["id"]]) ** 2
                 if by_overlap else 1.0 / (1 + uses[r["id"]]) for r in cands]
            r = rng.choices(cands, w)[0]
            cands.remove(r)
            chosen.append(r)
        return chosen
    same = [r for r in pool if r["meta"]["family"] == fam]
    rel = [r for r in pool if r["meta"]["family"] != fam and overlap(r) >= 2]
    # resumes built for THIS JD (same split) come first: they are the realistic strong applicants
    built_for = [r for r in pool if jd_id is not None and r["meta"].get("target_jd") == jd_id]
    chosen = take(built_for, min(len(built_for), max(1, n_same - 2)))
    chosen += take([r for r in same if r not in chosen], n_same - len(chosen), by_overlap=True)
    chosen += take([r for r in rel if r not in chosen], n_rel)
    rest = [r for r in pool if r not in chosen]
    chosen += take(rest, n_same + n_rel + n_rand - len(chosen))
    for r in chosen:
        uses[r["id"]] += 1
    return chosen


def main():
    rng = random.Random(SEED)
    jds = {j["id"]: j for j in read_jsonl(DATA / "jds.jsonl")}
    split_jd = json.loads((DATA / "splits_jd.json").read_text(encoding="utf-8"))
    family = {int(k): v["family"] for k, v in split_jd["jd_info"].items()}
    resumes = read_jsonl(DATA / "resumes" / "resumes.jsonl")
    print(f"{len(jds)} JDs, {len(resumes)} resumes")

    # read every PDF once: this text is what all models see
    parsed = []
    for r in resumes:
        p = pdf_to_lines(r["pdf"])
        r["pdf_text"] = "\n".join(p.lines)
        parsed.append({"id": r["id"], "pdf_text": r["pdf_text"], "hidden_chars": p.hidden_chars})
    write_jsonl(DATA / "resumes" / "resumes_parsed.jsonl", parsed)

    split_res = {sp: sorted(r["id"] for r in resumes if r["meta"]["split"] == sp) for sp in ("gold", "val", "train")}
    (DATA / "splits_resume.json").write_text(json.dumps({"seed": SEED, **split_res}, indent=1), encoding="utf-8")
    rmap = {r["id"]: r for r in resumes}

    def build(split: str) -> list[dict]:
        pool = [rmap[i] for i in split_res[split]]
        uses: Counter = Counter()
        rows = []
        for jid in split_jd[split]:
            pj = parse_jd_record(jds[jid])
            sk = extract_jd_skills(pj)
            for r in pick_resumes(rng, pj, family[jid], sk, pool, uses, *PER_JD[split], jd_id=jid):
                lab = weak_label(pj, sk, r["meta"], family[jid])
                rows.append({"pair_id": f"{jid}__{r['id']}", "jd_id": jid, "resume_id": r["id"],
                             "jd_family": family[jid], "resume_family": r["meta"]["family"],
                             "label_source": "rubric on generator ground truth", **lab})
        return rows

    train, val, gold = build("train"), build("val"), build("gold")
    what_if = {f"{int(a * 100)}/{int(t * 100)}": dict(Counter(r["_what_if"][k] for r in train + val + gold))
               for k, (a, t) in enumerate(WHAT_IF)}
    for r in train + val + gold:
        r.pop("_what_if")
    for g in gold:   # rubric output becomes SUGGESTIONS for the hand-labelling tool, never the gold label itself
        g["suggested"] = {k: g.pop(k) for k in ("score", "verdict", "matched", "missing", "eligible", "coverage_required")}
        g["label_source"] = "hand (pending)"
    write_jsonl(DATA / "pairs_train.jsonl", train)
    write_jsonl(DATA / "pairs_val.jsonl", val)
    write_jsonl(DATA / "gold_candidates.jsonl", gold, readable=True)

    # ---- report
    def summary(rows, key=lambda r: r):
        v = Counter(key(r)["verdict"] for r in rows)
        fails = Counter(k for r in rows for k, s in key(r)["eligible"].items() if s == "fail")
        return {"pairs": len(rows), "jds": len({r["jd_id"] for r in rows}), "resumes": len({r["resume_id"] for r in rows}),
                "verdicts": dict(v), "eligibility_fails": dict(fails),
                "same_family_share": round(sum(r["jd_family"] == r["resume_family"] for r in rows) / len(rows), 2)}
    report = {"train": summary(train), "val": summary(val), "gold (suggested)": summary(gold, lambda r: r["suggested"]),
              "resume_split": {k: len(v) for k, v in split_res.items()}}
    (DATA / "pairs_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"resume split: {report['resume_split']}")
    print(f"{'split':18s}{'pairs':>6s}{'JDs':>5s}{'res':>5s}{'apply':>7s}{'tweak':>7s}{'skip':>6s}   eligibility fails")
    for name, s in report.items():
        if name == "resume_split":
            continue
        v = s["verdicts"]
        print(f"{name:18s}{s['pairs']:6d}{s['jds']:5d}{s['resumes']:5d}{v.get('apply', 0):7d}"
              f"{v.get('tweak resume first', 0):7d}{v.get('skip', 0):6d}   {s['eligibility_fails']}")
    print(f"total labelled pairs: {len(train) + len(val)} by rubric + {len(gold)} to label by hand")
    n = len(train) + len(val) + len(gold)
    print(f"\nverdict cut-offs (apply / tweak, % of required skills shown) -> share of all {n} pairs")
    for name, c in what_if.items():
        print(f"  {name:>6s}   apply {c.get('apply', 0) / n:5.0%}   tweak {c.get('tweak resume first', 0) / n:5.0%}"
              f"   skip {c.get('skip', 0) / n:5.0%}" + ("   <- current" if name == f"{int(APPLY_AT * 100)}/{int(TWEAK_AT * 100)}" else ""))
    report["what_if_cutoffs"] = what_if
    (DATA / "pairs_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
