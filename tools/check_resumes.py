"""Read every generated resume PDF back and compare it with the generator's ground truth.

This measures how reliably the PDF reader + parsers recover what the resume really says, before any
model is involved. Run after gen_resumes:  uv run python tools/check_resumes.py
"""
from collections import Counter
from pathlib import Path

from rozgar.io_utils import read_jsonl
from rozgar.resume import pdf_to_lines, resume_facts
from rozgar.skills import extract_resume_skills, find_phrase

recs = read_jsonl(Path("data/resumes/resumes.jsonl"))
n = len(recs)
ok = Counter()
sk_tp = sk_fn = sk_fp = lt_found = lt_total = 0
examples: dict[str, list] = {}

for r in recs:
    m = r["meta"]
    lines = pdf_to_lines(r["pdf"]).lines
    f = resume_facts(lines)
    ok["graduation year"] += f.grad_year == m["grad_year"]
    ok["degree"] += m["degree_canon"] in f.degrees
    ok["city"] += f.city == m["city"]
    ok["full-time months (±1)"] += abs(f.ft_months - m["ft_months"]) <= 1
    ok["internship months (±1)"] += abs(f.intern_months - m["intern_months"]) <= 1
    for k, good in (("graduation year", f.grad_year == m["grad_year"]), ("city", f.city == m["city"]),
                    ("internship months (±1)", abs(f.intern_months - m["intern_months"]) <= 1)):
        if not good and len(examples.setdefault(k, [])) < 3:
            examples[k].append(r["id"])
    found = set(extract_resume_skills(lines).hits)
    truth = set(m["skills"])
    sk_tp += len(found & truth)
    sk_fn += len(truth - found)
    sk_fp += len(found - truth)
    for t in m["longtail"]:
        lt_total += 1
        lt_found += find_phrase(lines, t) is not None

print(f"{n} resumes read back from PDF\n")
print(f"{'field':26s}correct")
for k, v in ok.items():
    print(f"{k:26s}{v}/{n} = {v / n:.1%}")
print(f"\nskill-list skills:   recall {sk_tp / (sk_tp + sk_fn):.1%}  precision {sk_tp / (sk_tp + sk_fp):.1%}"
      f"   (missed {sk_fn}, extra {sk_fp}, of {sk_tp + sk_fn} true skills)")
if lt_total:
    print(f"long-tail tools:     found by exact phrase {lt_found}/{lt_total} = {lt_found / lt_total:.1%}"
          "   (misses are mostly the vendor-dropped spellings, by design)")
for k, ids in examples.items():
    print(f"examples of wrong {k}: {ids}")
print("\ngraduation years:", dict(sorted(Counter(r["meta"]["grad_year"] for r in recs).items())))
print("top cities:", Counter(r["meta"]["city"] for r in recs).most_common(6))
