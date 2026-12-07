"""Split the real JDs into adversarial / gold / validation / training, ONCE, before anything else.

Why first: the skill taxonomy and the resume generator are tuned on JDs. If they looked at the
gold or adversarial JDs, the test numbers would be optimistic (leakage). So the held-out JDs are
chosen and frozen here, and everything downstream may only learn from the training JDs.

How:
  1. Tag every JD: role family (from its skills + title), batch stated, 2+ years, 1-2 years,
     internship, remote. "Usable for testing" = at least 4 recognised skills.
  2. JDs from the same company, and near-duplicate JDs (word-5-gram Jaccard >= 0.8), form one group
     and always go to the same split (no company boilerplate shared between training and test).
     Multi-role or generic postings ("Various Roles", "SDE1 / SDE2 / SDE3 ...") have no single right
     answer, so they are kept out of gold/adversarial/validation.
  3. Adversarial (10 JDs): the cases the rules require need JDs that really state them:
     3 with a batch (wrong-batch case), 3 with 2+ years (fresher-vs-2y case),
     2 internships (senior-vs-intern case), 2 with 1-2 years (experience-only-as-dates case).
     The other adversarial cases (stuffing, hidden text, synonyms, Hinglish) reuse these JDs.
  4. Gold (12 JDs): random search (seeded) for the 12-JD set whose role mix best matches all JDs,
     with at least 2 batch, 1 two-plus-years, 3 internship, 2 one-plus-year and 1 remote JD,
     so every eligibility rule is tested on hand-labelled data.
  5. Validation (20 JDs): at least 1 batch and 1 two-plus-years JD, rest stratified by role family.
     Training: everything else.

Usage: uv run python -m rozgar.split_jds          -> data/splits_jd.json (+ printed summary)
Re-running gives the same split (fixed seed). Do NOT change it after labelling has started.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .io_utils import read_jsonl
from .jd import parse_jd_record
from .leakage import near_dup_clusters
from .pairs import infer_family
from .skills import extract_jd_skills

DATA = Path("data")
SEED = 2026
N_GOLD, N_VAL = 12, 20
ADV_NEEDS = {"batch": 3, "exp2y": 3, "intern": 2, "exp1y": 2}
GOLD_NEEDS = {"batch": 2, "exp2y": 1, "intern": 3, "exp1y": 2, "remote": 1}
MIN_SKILLS_HELD_OUT = 4


def tag_jds(recs: list[dict]) -> dict[int, dict]:
    info = {}
    for r in recs:
        pj = parse_jd_record(r)
        sk = extract_jd_skills(pj)
        lo = (r.get("experience") or {}).get("min_months")   # from the JD's own Experience field
        tags = set()
        if pj.batches:
            tags.add("batch")
        if lo is not None and lo >= 24:
            tags.add("exp2y")
        elif lo is not None and lo >= 12:
            tags.add("exp1y")
        if pj.is_internship:
            tags.add("intern")
        if pj.remote:
            tags.add("remote")
        info[r["id"]] = {"id": r["id"], "title": r["title"], "company": r.get("company", ""),
                         "family": infer_family(sk, pj.title), "n_skills": len(sk), "tags": sorted(tags),
                         "batches": pj.batches, "experience": (r.get("experience") or {}).get("label")}
    return info


def main():
    rng = random.Random(SEED)
    recs = read_jsonl(DATA / "jds.jsonl")
    info = tag_jds(recs)

    # groups = same company OR near-duplicate text (union-find); a group is assigned as a whole
    parent = {r["id"]: r["id"] for r in recs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    by_company: dict[str, list[int]] = {}
    for r in recs:
        by_company.setdefault((r.get("company") or "").strip().lower() or f"?{r['id']}", []).append(r["id"])
    for g in list(by_company.values()) + near_dup_clusters({r["id"]: r["text"] for r in recs}):
        for j in list(g)[1:]:
            parent[find(j)] = find(list(g)[0])
    members: dict[int, list[int]] = {}
    for r in recs:
        members.setdefault(find(r["id"]), []).append(r["id"])
    members = {min(v): sorted(v) for v in members.values()}
    for g, v in members.items():   # a group carries the tags of all its JDs
        info[g]["group_tags"] = sorted({t for j in v for t in info[j]["tags"]})
    reps = sorted(members)
    rng.shuffle(reps)
    generic = lambda j: info[j]["title"].count("/") >= 2 or "various" in info[j]["title"].lower()
    usable = [g for g in reps if all(info[j]["n_skills"] >= MIN_SKILLS_HELD_OUT and not generic(j) for j in members[g])]

    # ---- adversarial: JDs that genuinely state what each adversarial case needs
    adv: list[int] = []
    for tag, n in ADV_NEEDS.items():
        cands = [g for g in usable if g not in adv and tag in info[g]["group_tags"]]
        cands.sort(key=lambda g: -info[g]["n_skills"])  # richest JDs make the clearest test cases
        adv += cands[:n]
        if len(cands) < n:
            print(f"WARNING: only {len(cands)} JDs tagged {tag} for the adversarial set")

    # ---- gold: random search for a representative set that covers every eligibility rule
    pool = [g for g in usable if g not in adv]
    all_fam = Counter(i["family"] for i in info.values())
    total = sum(all_fam.values())

    def score(cand):
        fam = Counter(info[j]["family"] for g in cand for j in members[g])
        n = sum(fam.values())
        fit = -sum(abs(fam[f] / n - c / total) for f, c in all_fam.items())  # role-mix match
        fit -= 0.5 * abs(n - N_GOLD) / N_GOLD                                  # groups can hold >1 JD
        tags = Counter(t for g in cand for j in members[g] for t in info[j]["tags"])
        short = sum(max(0, n - tags[t]) for t, n in GOLD_NEEDS.items())
        return fit - 1.0 * short

    best, best_s = None, -1e9
    for _ in range(4000):
        cand = rng.sample(pool, N_GOLD)
        s = score(cand)
        if s > best_s:
            best, best_s = cand, s
    gold = sorted(best)

    # ---- validation: stratified by family from the rest; training: everything else
    rest = [g for g in reps if g not in adv and g not in gold]
    val_pool = [g for g in rest if g in usable]
    val_fixed = []
    for tag in ("batch", "exp2y"):
        c = [g for g in val_pool if tag in info[g]["group_tags"] and g not in val_fixed]
        val_fixed += c[:1]
    by_fam: dict[str, list[int]] = {}
    for g in val_pool:
        if g in val_fixed:
            continue
        by_fam.setdefault(info[g]["family"], []).append(g)
    n_left = N_VAL - sum(len(members[g]) for g in val_fixed)
    n_pool = sum(len(v) for v in by_fam.values())
    quota = {f: n_left * len(v) / n_pool for f, v in by_fam.items()}
    take = {f: int(q) for f, q in quota.items()}
    for f in sorted(quota, key=lambda f: -(quota[f] - int(quota[f])))[:n_left - sum(take.values())]:
        take[f] += 1
    val = sorted(val_fixed + [g for f, v in by_fam.items() for g in v[:take[f]]])
    train = sorted(g for g in rest if g not in val)

    expand = lambda gs: sorted(j for g in gs for j in members[g])
    split = {"adversarial": expand(adv), "gold": expand(gold), "val": expand(val), "train": expand(train)}
    assert sum(map(len, split.values())) == len(recs)
    assert not set(split["train"]) & (set(split["gold"]) | set(split["adversarial"]) | set(split["val"]))
    out = {"seed": SEED, "counts": {k: len(v) for k, v in split.items()},
           "groups_kept_together": [members[g] for g in members if len(members[g]) > 1],
           **split, "jd_info": {str(k): v for k, v in sorted(info.items())}}
    (DATA / "splits_jd.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- summary
    print(f"{len(recs)} JDs -> " + ", ".join(f"{k} {v}" for k, v in out["counts"].items()))
    print(f"company / near-duplicate groups kept together: {len(out['groups_kept_together'])}")
    for s_ in ("gold", "adversarial", "val"):   # verify: no company appears in two splits
        cos = {(info[j]["company"] or "").lower() for j in split[s_]}
        assert not cos & {(info[j]["company"] or "").lower() for j in split["train"]}, s_
    fams = sorted(all_fam, key=lambda f: -all_fam[f])
    print(f"\n{'family':14s}{'all':>5s}{'gold':>6s}{'adv':>5s}{'val':>5s}{'train':>7s}")
    for f in fams:
        c = [sum(info[j]["family"] == f for j in split[s]) for s in ("gold", "adversarial", "val", "train")]
        print(f"{f:14s}{all_fam[f]:5d}{c[0]:6d}{c[1]:5d}{c[2]:5d}{c[3]:7d}")
    print(f"\n{'tag':8s}{'all':>5s}{'gold':>6s}{'adv':>5s}{'val':>5s}{'train':>7s}")
    for t in ("batch", "exp2y", "exp1y", "intern", "remote"):
        c = [sum(t in info[j]["tags"] for j in split[s]) for s in ("gold", "adversarial", "val", "train")]
        print(f"{t:8s}{sum(t in i['tags'] for i in info.values()):5d}{c[0]:6d}{c[1]:5d}{c[2]:5d}{c[3]:7d}")
    for s in ("gold", "adversarial"):
        print(f"\n{s} JDs:")
        for j in split[s]:
            i = info[j]
            print(f"  {j:4d}  {i['title'][:42]:42s} {i['company'][:18]:18s} {i['family']:13s} {','.join(i['tags']) or '-'}")


if __name__ == "__main__":
    main()
