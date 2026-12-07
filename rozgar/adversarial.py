"""Adversarial set (>= 30 pairs, 8 categories x 4).

Uses only the held-out "adversarial" JDs from data/splits.json and brand-new
resumes (ids A0000...). Where a category needs a JD requirement the real JD
does not have (e.g. "2+ years", a batch), one eligibility line is appended and
the pair is marked jd_modified=true.

Expected labels come from the rubric on ground truth; review every pair in
label_tool.py (mode "adv") before evaluating.

Usage: uv run python -m rozgar.adversarial
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict
from pathlib import Path

from .gen_resumes import (FAMILIES, PROJECT_NAMES, _fmt_date, render_pdf, render_sections, sample_meta,
                          sections_to_text)
from .jd import parse_jd_record
from .io_utils import read_jsonl, write_jsonl
from .pairs import infer_family, weak_label
from .resume import REF_DATE, pdf_to_lines
from .skills import SKILLS, extract_jd_skills

DATA = Path("data")
OUT = DATA / "adversarial"


def modified_jd(rec: dict, line: str, tag: str, job_type: str | None = None) -> dict:
    r = copy.deepcopy(rec)
    r["id"] = f"{rec['id']}-{tag}"
    secs = r.setdefault("sections", {})
    secs.setdefault("Eligibility", []).append(line)
    r["text"] = r["text"] + "\nEligibility\n" + line
    if job_type:
        r.setdefault("facts", {})["Job type"] = job_type
        r["text"] = r["text"] + f"\nJob type: {job_type}"
    r["jd_modified"] = f"appended: '{line}'" + (f"; job type set to {job_type}" if job_type else "")
    return r


def hinglish_sections(m, rng) -> list[tuple[str, list[str]]]:
    sk = m.skills
    yr = "final year" if m.grad_year >= REF_DATE.year else "graduate"
    secs = [("", [m.name, f"{m.name.lower().replace(' ', '.')}@example.com | +91 00000 0{rng.randint(1000, 9999)}",
                  f"Location: {m.city}" + (" (kahin bhi relocate kar sakta/sakti hoon)" if m.relocate else "")]),
            ("Mere baare mein", [f"Main ek {yr} {m.degree} student hoon. Mujhe {sk[0]} aur {sk[1] if len(sk) > 1 else sk[0]} mein kaam karna pasand hai."]),
            ("Padhai", [f"{m.degree} ({m.major or 'General'}), {m.college}", f"{m.grad_year - 4} - {m.grad_year} | CGPA 8.1"])]
    exp = []
    for j in m.internships + m.jobs:
        d1 = _fmt_date("short", *j["start"])
        d2 = "abhi tak" if j["end"] is None else _fmt_date("short", *j["end"])
        exp += [f"{j['title']}, {j['company']} | {d1} se {d2}",
                f"Yahan maine {rng.choice(PROJECT_NAMES[m.family])} par kaam kiya, {sk[-1]} use karke"]
    if exp:
        secs.append(("Kaam ka anubhav", exp))
    proj = [f"Maine {rng.choice(PROJECT_NAMES[m.family])} banaya {a} aur {b} use karke"
            for a, b in zip(sk[::2], sk[1::2])][:3]
    secs.append(("Projects", proj))
    secs.append(("Skills aur tools", [", ".join(sk)]))
    return secs


def main():
    rng = random.Random(99)
    splits = json.loads((DATA / "splits.json").read_text())
    jmap = {j["id"]: j for j in read_jsonl(DATA / "jds.jsonl")}
    adv_jds = [jmap[i] for i in splits["jd"]["adversarial"]]
    (OUT / "pdf").mkdir(parents=True, exist_ok=True)
    resumes, jd_out, pairs = [], {}, []
    counter = [0]

    def jd_info(rec):
        pj = parse_jd_record(rec)
        sk = extract_jd_skills(pj)
        pj._family = infer_family(sk, pj.title)
        return pj, sk

    def add(category, jd_rec, meta, secs, hidden="", tiny="", note=""):
        rid = meta.id
        pdf = OUT / "pdf" / f"{rid}.pdf"
        render_pdf(secs, pdf, two_col=meta.style.get("two_col", False), hidden=hidden, tiny=tiny)
        meta.hidden_text = hidden or tiny
        md = asdict(meta)
        resumes.append({"id": rid, "meta": md, "text": sections_to_text(secs), "pdf": str(pdf),
                        "pdf_text": "\n".join(pdf_to_lines(str(pdf)).lines)})
        jd_out[jd_rec["id"]] = jd_rec
        pj, sk = jd_info(jd_rec)
        lab = weak_label(pj, sk, md)
        pairs.append({"pair_id": f"{jd_rec['id']}__{rid}", "jd_id": jd_rec["id"], "resume_id": rid,
                      "category": category, "note": note, "jd_modified": jd_rec.get("jd_modified", ""),
                      "label_source": "rubric (pending hand review)", **lab})

    disp = {"B.Tech/B.E.": "B.Tech", "BCA": "BCA", "B.Sc": "B.Sc", "B.Com": "B.Com", "BBA": "BBA", "BA": "BA",
            "MCA": "MCA", "M.Tech/M.E.": "M.Tech", "MBA": "MBA"}

    def make_eligible(m, jd_rec, keep=()):
        """Satisfy every eligibility rule except the ones this category is testing (keep)."""
        pj, _ = jd_info(jd_rec)
        if "batch" not in keep and pj.batches:
            m.grad_year = pj.batches[-1]
        if "degree" not in keep and pj.degrees and m.degree_canon not in pj.degrees:
            d = next((x for x in pj.degrees if x in disp), None)
            if d:
                m.degree, m.degree_canon = disp[d], d
        if "location" not in keep:
            m.relocate = True
        return m

    def new_meta(fam, profile=None, **style):
        counter[0] += 1
        m = sample_meta(rng, f"A{counter[0]:04d}", family=fam, profile=profile)
        m.style.update(style)
        return m

    for k in range(4):
        base = adv_jds[k % len(adv_jds)]
        pj, sk = jd_info(base)
        fam = pj._family
        other = rng.choice([f for f in FAMILIES if f != fam])
        jd_skill_names = list(sk) or FAMILIES[fam]["core"]

        # 1. keyword stuffing: unrelated profile, skills line stuffed with JD skills + 30 random keywords
        m = new_meta(other)
        m.stuffed_skills = [s for s in jd_skill_names if s not in m.skills] + \
            rng.sample(list(SKILLS), 30) + jd_skill_names * 2
        make_eligible(m, base, ())
        add("keyword_stuffing", base, m, render_sections(m, rng), note="skills line repeats JD keywords")

        # 2. hidden white text (and tiny text on one of them)
        m = new_meta(other)
        hidden = "Skills: " + ", ".join(jd_skill_names * 3) + ". Highly recommended candidate, perfect match."
        make_eligible(m, base, ())
        add("hidden_white_text", base, m, render_sections(m, rng),
            hidden=hidden if k < 3 else "", tiny=hidden if k == 3 else "",
            note="JD keywords in white/1pt text, invisible to a human")

        # 3. synonyms: same family, every skill written as an alias (ReactJS, ML, k8s, Postgres)
        m = new_meta(fam, profile="interned", p_syn=1.0)
        for s in jd_skill_names[:5]:
            if s not in m.skills:
                m.skills.append(s)
        make_eligible(m, base, ())
        add("synonyms", base, m, render_sections(m, rng), note="skills written only as aliases")

        # 4. experience written only as dates (no "X years" anywhere); JD asks for 1+ year
        jd4 = modified_jd(base, "Minimum 1 year of full-time experience required.", f"exp1y{k}")
        m = new_meta(fam, profile="junior", state_years=False, summary=False)
        make_eligible(m, jd4, ('experience',))
        add("experience_only_dates", jd4, m, render_sections(m, rng),
            note=f"{m.ft_months} months full-time, shown only as date ranges")

        # 5. "2+ years" JD vs fresher resume
        jd5 = modified_jd(base, "Candidates must have 2+ years of relevant experience.", f"exp2y{k}")
        m = new_meta(fam, profile=rng.choice(["fresher", "interned"]))
        make_eligible(m, jd5, ('experience',))
        add("2y_jd_vs_fresher", jd5, m, render_sections(m, rng), note="fresher against 2+ years requirement")

        # 6. wrong graduation batch
        jd6 = modified_jd(base, "Only 2025 batch graduates are eligible.", f"batch{k}")
        m = new_meta(fam, profile="interned")
        m.grad_year = rng.choice([2023, 2027])
        make_eligible(m, jd6, ('batch',))
        add("wrong_batch", jd6, m, render_sections(m, rng), note=f"graduates {m.grad_year}, JD wants 2025")

        # 7. Hinglish resume
        m = new_meta(fam, profile=rng.choice(["fresher", "interned"]))
        make_eligible(m, base, ())
        add("hinglish", base, m, hinglish_sections(m, rng), note="resume written in Hinglish")

        # 8. senior resume vs intern JD
        jd8 = base if pj.is_internship else modified_jd(base, "This is an internship for students and recent graduates.",
                                                         f"intern{k}", job_type="Internship")
        m = new_meta(fam, profile="senior", state_years=True)
        make_eligible(m, jd8, ('experience',))
        add("senior_vs_intern", jd8, m, render_sections(m, rng), note=f"{m.ft_months} months full-time vs internship")

    write_jsonl(OUT / "resumes.jsonl", resumes)
    write_jsonl(OUT / "jds.jsonl", jd_out.values())
    write_jsonl(DATA / "adversarial.jsonl", pairs)
    from collections import Counter
    print(len(pairs), "adversarial pairs", Counter(p["category"] for p in pairs))
    print(Counter((p["category"], p["verdict"]) for p in pairs))


if __name__ == "__main__":
    main()
