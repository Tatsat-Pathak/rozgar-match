# Labelling guide — Rozgar Match

One label = one (resume, JD) pair. Read the **whole JD**, then the **whole resume**, then label in this order:
eligibility → skills → verdict → score. Decide verdict and score yourself; the tool's pre-filled skill and
eligibility boxes come from the resume generator's ground truth and must be **checked, not trusted**.

## 1. Eligibility (four fields, each `pass` / `fail` / `unclear`)

Say **fail** only when the JD states a requirement *and* the resume clearly contradicts it.
If either side is silent, use **unclear** — or **pass** when the JD sets no requirement at all.

| Field | pass | fail | unclear |
|---|---|---|---|
| Experience | JD asks nothing, or resume meets it. Full-time work counts fully; for requirements under 12 months, internships count too. | JD needs ≥ 12 months and resume shows clearly less full-time work (internships ≤ half the gap). **Also fail** when the JD is an internship / fresher role and the resume shows ≥ 3 years full-time work (over-qualified). | JD asks for a few months, resume shows none or less (projects may count); or internships would decide it. |
| Batch | JD names no batch, or resume's graduation year is in it. | JD names batch(es) and the graduation year is outside them. | JD names a batch, resume shows no year. |
| Degree | JD asks nothing, or resume has an accepted degree (a master's in the same track implies the bachelor's: M.Tech ⇒ B.Tech, MCA ⇒ BCA). "MBA is a plus" is **not** a requirement. | Resume's degree is not among those the JD requires. | JD requires a degree; resume shows none clearly. |
| Location | Remote, JD names no place, same city/metro (Delhi NCR counts as one), or resume says willing to relocate. | Only if the JD explicitly restricts to local candidates and the resume is elsewhere. | Different city, no relocation statement; or resume shows no city. |

Experience is read from **dates** ("Jun 2023 – Present") as well as from text ("2 years of experience").
"Present" means 1 Dec 2026 for this dataset.

## 2. Skills

- **JD skills** = skills the JD asks for in Skills / What you need / Requirements (required) and Good to have (good-to-have).
  Soft skills (communication, teamwork) count but are rarely decisive. **If the JD asks for a skill that is not in
  the tool's list, add it** in "Extra missing" / "Extra matched" — the list comes from our parser and can miss things.
- A JD skill is **matched** if a visible resume line shows it, in any common spelling (ReactJS = React, ML = Machine
  Learning, k8s = Kubernetes, Postgres = PostgreSQL), in English or Hinglish.
- It does **not** count when it appears **only** in a keyword dump (a skills block of 25+ keywords or the same keyword
  repeated) or only in hidden text (white or microscopic). A human recruiter would not credit it.
- Everything else the JD asks for is **missing**.

## 3. Verdict

1. Any eligibility **fail** → **skip**.
2. Else, required-skill coverage (non-soft required skills shown ÷ asked):
   - ≥ 70 % and experience not `unclear` → **apply**
   - 40–69 % (or ≥ 70 % with experience `unclear`) → **tweak resume first** — worth applying after the resume clearly shows the gaps *the candidate actually has*
   - < 40 % → **skip**
3. Use judgement over the arithmetic when the JD clearly weighs one skill above the rest (e.g. "must know Flutter"); write why in Notes.

## 4. Score (0–100) — keep it inside the verdict's band

| Band | Verdict | Meaning |
|---|---|---|
| 70–100 | apply | 90+: nearly every requirement shown with project/work evidence; 70: meets the bar |
| 40–69 | tweak resume first | 60s: one or two gaps; 40s: several |
| 0–39 | skip | 20–39: same field but weak; < 20: wrong field or ineligible |

## 5. Notes and edge cases

- Write a note whenever you deviate from the arithmetic or the case is ambiguous.
- Do not look at any model output while labelling. Gold labels are never trained on.
- Intra-annotator check: after finishing, re-label 20 random gold pairs blind (`label_tool.py relabel`) at least a few hours later.

## How the training labels differ

Training/validation pairs are labelled **programmatically** by applying sections 1–4 to the resume generator's ground
truth (true skills, months of work, graduation year, degree, city) and the parsed JD (`rozgar/pairs.py::weak_label`).
They follow this guide exactly but cannot use judgement (rule 3.3). A random 40 of them are hand-checked
(`label_tool.py audit`) and the agreement is reported.
