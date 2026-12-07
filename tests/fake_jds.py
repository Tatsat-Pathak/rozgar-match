"""OFFLINE TEST FIXTURE ONLY. Writes fake JDs in the scraper's format so the pipeline
can be smoke-tested without network. Never used for any reported number.

Usage: python tests/fake_jds.py <out_dir>/jds.jsonl
"""
import json
import random
import sys

from rozgar.taxonomy import CITIES, FAMILIES

rng = random.Random(0)
out = []
for i in range(170):
    fam = rng.choice(list(FAMILIES))
    f = FAMILIES[fam]
    title = rng.choice(f["titles"])
    sk = f["core"] + rng.sample(f["extra"], min(3, len(f["extra"])))
    nice = rng.sample(f["extra"], min(2, len(f["extra"])))
    city = rng.choice(list(CITIES))
    intern = "Intern" in title
    exp = rng.choice(["0-1 years", "Fresher", "2-4 months", "0-2 years"]) if not intern else rng.choice(["2-4 months", "Fresher"])
    elig = [rng.choice(["Bachelor's degree required.", "B.Tech/B.E. or BCA graduates.", "Any graduate can apply.", "BBA/MBA preferred."])]
    if rng.random() < 0.3:
        elig.append(f"Open to {rng.choice(['2025', '2025 and 2026', '2026'])} batch.")
    facts = {"Company": f"Co{i}", "Role": title, "Location": "Remote" if rng.random() < .15 else f"{city}, India",
             "Work mode": "On-site", "Job type": "Internship" if intern else "Full-time", "Experience": exp,
             "Skills": ", ".join(sk[:4])}
    secs = {"Job description": [f"We are hiring a {title} at Co{i}."],
            "What you will do": [f"Work with {sk[0]} and {sk[-1]} on real projects.", "Collaborate with the team."],
            "What you need": [f"Knowledge of {s}" for s in sk],
            "Good to have": [f"Exposure to {s}" for s in nice], "Eligibility": elig,
            "Pay and perks": ["Stipend of up to 20K per month."]}
    text = "\n".join([title] + [f"{k}: {v}" for k, v in facts.items()] + [x for k, v in secs.items() for x in [k] + v])
    out.append({"id": 1000 + i, "url": f"https://example.invalid/job/x-{1000 + i}", "title": title, "facts": facts,
                "sections": secs, "text": text})
with open(sys.argv[1], "w") as fh:
    for r in out:
        fh.write(json.dumps(r) + "\n")
print(len(out), "fake JDs")
