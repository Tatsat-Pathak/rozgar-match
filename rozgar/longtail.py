"""Collect long-tail skills per role family from the TRAINING JDs only.

A long-tail skill = an entry in a training JD's Skills field that is not on the skill list
(taxonomy.py) but names a concrete skill (skills.open_vocab_item), e.g. Snowflake, Airflow, TestNG.
The resume generator draws from these pools so that synthetic resumes can show such skills too.

Gold, validation and adversarial JDs are never read, so no test-set skill leaks into the resumes.

Usage: uv run python -m rozgar.longtail   -> data/longtail_skills.json (+ printed summary)
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .io_utils import read_jsonl
from .skills import canonicalize, find_in_line, open_vocab_item

DATA = Path("data")


VENDORS = {"adobe", "oracle", "microsoft", "google", "apache", "aws", "amazon", "azure", "sap", "salesforce", "ibm",
           "atlassian", "cisco", "vmware", "red", "spring", "katalon", "tricentis", "mulesoft", "servicenow", "zoho"}


def looks_like_tool(name: str) -> bool:
    """Keep names of tools/technologies; drop generic phrases ("Architecture", "Data Management").
    Signals: an inner capital (ClickHouse, iOS), an acronym (CCNA, DNS), a digit (S3, 4G), or a vendor prefix."""
    core = re.sub(r"\(.*?\)", "", name).strip()          # "Artificial Intelligence (AI)" -> judge the words
    words = core.split()
    if not words:
        return False
    if any(re.search(r"[a-z][A-Z]", w) for w in words):   # inner capital
        return True
    if any(len(w) >= 2 and w.isupper() and w.isalpha() for w in words) and len(words) <= 2:
        return True                                         # acronym, short phrase
    if any(ch.isdigit() for ch in core):
        return True
    return words[0].lower() in VENDORS and len(words) >= 2  # "Adobe Experience Manager", "Oracle APEX"


def skills_field(rec: dict) -> list[str]:
    return [re.sub(r"\s+", " ", s).strip() for s in re.split(r"[,;|]", rec["facts"].get("Skills", "")) if s.strip()]


def main():
    split = json.loads((DATA / "splits_jd.json").read_text(encoding="utf-8"))
    train_ids = set(split["train"])
    family = {int(k): v["family"] for k, v in split["jd_info"].items()}
    recs = [r for r in read_jsonl(DATA / "jds.jsonl") if r["id"] in train_ids]

    jds_per_skill: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    spelling: dict[str, str] = {}
    for r in recs:
        for item in skills_field(r):
            if canonicalize(item) or find_in_line(item):
                continue                      # already handled by the skill list
            ov = open_vocab_item(item)
            if not ov or not looks_like_tool(ov):
                continue                      # vague, cut-off, or a generic phrase rather than a tool
            key = ov.lower()
            spelling.setdefault(key, ov)      # keep the first spelling seen
            jds_per_skill[family[r["id"]]][key].add(r["id"])

    by_family = {
        fam: sorted(({"skill": spelling[k], "n_jds": len(ids), "jd_ids": sorted(ids)} for k, ids in sk.items()),
                    key=lambda x: (-x["n_jds"], x["skill"].lower()))
        for fam, sk in sorted(jds_per_skill.items())
    }
    out = {"source": "Skills field of the training JDs only (data/splits_jd.json 'train')",
           "n_training_jds": len(recs),
           "n_skills": len({k for sk in jds_per_skill.values() for k in sk}),
           "by_family": by_family}
    (DATA / "longtail_skills.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{out['n_skills']} long-tail skills from {len(recs)} training JDs -> data/longtail_skills.json")
    for fam, items in by_family.items():
        print(f"  {fam:13s}{len(items):4d}  e.g. {', '.join(x['skill'] for x in items[:6])}")


if __name__ == "__main__":
    main()
