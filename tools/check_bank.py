"""Verify data/resume_bank.json: each project/role text must show EXACTLY the skills in its stack.

For every entry:
  * missing = stack skills the text does not show (the matcher could never find them)  -> error
  * extra   = skill-list skills the text shows but the stack does not list (ground truth would be wrong) -> error
  * unknown = stack names that are neither on the skill list nor a long-tail tool -> error
Run: uv run python -m tools.check_bank
"""
import json
import sys
from pathlib import Path

from rozgar.skills import extract_resume_skills, find_phrase
from rozgar.taxonomy import SKILLS

bank = json.loads(Path("data/resume_bank.json").read_text(encoding="utf-8"))
lt_path = Path("data/longtail_skills.json")
longtail = {x["skill"] for v in json.loads(lt_path.read_text(encoding="utf-8"))["by_family"].values() for x in v} \
    if lt_path.exists() else set()

errors = n = 0
for fam, d in bank["families"].items():
    for kind in ("projects", "roles"):
        for e in d.get(kind, []):
            n += 1
            lines = [e["title"]] + e["bullets"]
            found = set(extract_resume_skills(lines).hits)
            stack = set(e["stack"])
            listed = {s for s in stack if s in SKILLS}
            other = stack - listed
            unknown = {s for s in other if s not in longtail}
            missing = (listed - found) | {s for s in other if find_phrase(lines, s) is None}
            extra = found - stack
            if missing or extra or unknown:
                errors += 1
                print(f"[{fam}/{kind}] {e['title']}")
                if missing: print(f"    stack but not in text : {sorted(missing)}")
                if extra:   print(f"    in text but not stack : {sorted(extra)}")
                if unknown: print(f"    unknown skill names   : {sorted(unknown)}")
# summary highlights: the clause must show only skills from its entry's stack (it is the same work)
for fam, d in bank["families"].items():
    for kind in ("projects", "roles"):
        for e in d.get(kind, []):
            if "highlight" not in e:
                errors += 1
                print(f"[{fam}/{kind}] {e['title']}: no summary highlight")
                continue
            n += 1
            extra = set(extract_resume_skills([e["highlight"]]).hits) - set(e["stack"])
            if extra:
                errors += 1
                print(f"[{fam}/{kind} highlight] {e['title']}\n    shows skills not in stack: {sorted(extra)}")
    # summary openers / goals must show NO skill of their own (only the {top3} slot names skills)
    for part in ("openers", "goals"):
        for t in d.get("summary", {}).get(part, []):
            n += 1
            found = set(extract_resume_skills([t.replace("{top3}", "").format(degree="B.Tech", stage="graduate")]).hits)
            if found:
                errors += 1
                print(f"[{fam}/summary {part}] {t[:60]}\n    shows skills {sorted(found)} (must not)")
# certifications / achievements: name text must show exactly its stack
for kind, key in (("certifications", "name"), ("achievements", "text")):
    for e in bank.get(kind, []):
        n += 1
        lines = [e[key] + (" - " + e["issuer"] if "issuer" in e else "")]
        found = set(extract_resume_skills(lines).hits)
        stack = set(e["stack"])
        lt_ok = {s for s in stack - set(SKILLS) if find_phrase(lines, s)}
        missing = ({s for s in stack if s in SKILLS} - found) | (stack - set(SKILLS) - lt_ok)
        extra = found - stack
        if missing or extra:
            errors += 1
            print(f"[{kind}] {e[key][:60]}\n    missing {sorted(missing)}  extra {sorted(extra)}")
# positions must show NO skill (they are pure context)
for t in bank.get("positions", []):
    n += 1
    found = set(extract_resume_skills([t]).hits)
    if found:
        errors += 1
        print(f"[positions] {t[:60]}\n    shows skills {sorted(found)} (positions must not)")
print("coursework -> skills:", {k: sorted(extract_resume_skills(v).hits) for k, v in bank.get("coursework", {}).items()})
print(f"\n{n} entries checked, {errors} with problems")
sys.exit(1 if errors else 0)
