# Labelling guide: Rozgar Match

One label = one (resume, JD) pair. The question every label answers: **should this fresher apply to this job,
and how good is the fit?** The same rules produce the programmatic training labels (`rozgar/pairs.py::weak_label`)
and the hand-labelled gold set, so a reviewer can read one document and know what every label means.

Label in this order: **eligibility → skills → verdict → score**. Read the whole JD, then the whole resume first.

---

## 1. Eligibility: four checks, each `pass` / `fail` / `unclear`

Say **fail** only when the JD states a requirement *and* the resume clearly contradicts it. If either side is silent,
say **unclear**, or **pass** when the JD sets no requirement at all.

| Check | pass | fail | unclear |
|---|---|---|---|
| **Experience** | JD asks for nothing; or the resume meets it. For a requirement of 12+ months only **full-time** work counts; under 12 months, internships count too. | JD needs 12+ months and full-time work + half the internship months is still short. **Also fail:** the JD is an internship / fresher role (max ≤ 2 years) and the resume shows 3+ years of full-time work (over-qualified). | JD needs 12+ months: full-time alone is short, but full-time + half the internships reaches it. JD asks for a few months and the resume shows less (projects may count). |
| **Batch** | JD names no batch; or the graduation year is one of the batches. | JD names batch(es) and the graduation year is outside them. | JD names a batch; resume shows no year. |
| **Degree** | JD asks for nothing; or the resume has an accepted degree. "Any graduate / Bachelor's" accepts every bachelor's **and** master's. A master's in the same track implies the bachelor's (M.Tech ⇒ B.Tech, MCA ⇒ BCA). "MBA is a plus" is not a requirement. | Resume's degree is not among the ones the JD requires (B.Com for "B.Tech/B.E. only"). | JD requires a degree; the resume shows none clearly. |
| **Location** | Remote; JD names no place; same city or metro area (Delhi NCR = Delhi, Noida, Gurugram, Ghaziabad, Faridabad; Ahmedabad = Gandhinagar); or the resume says willing to relocate. | Only if the JD explicitly accepts local candidates only and the resume is elsewhere. (Rare; none in this dataset.) | Different city with no relocation statement; or the resume shows no city. |

- Experience is read from **dates** ("Jun 2023 – Present") as well as from text ("2 years of experience").
  "Present" means **1 Dec 2026** for this dataset.
- Read the JD's **Experience** field first ("0-1 years", "Fresher"). A "2 years of X is a plus" line in the body is
  not the requirement.
- A JD with "Bachelor's or Master's", or "Graduate or Post Graduate", means a bachelor's is enough.

## 2. Skills

- **JD skills** are the ones the JD asks for in its Skills field and its requirement sections ("What you need",
  "Requirements", "Eligibility", "Must have") = **required**, and "Good to have / Preferred / Bonus" = **good to
  have**. Duties ("What you will do") describe the team's work, not what a fresher must already know.
- The label tool lists the JD skills our parser found, marked `[required]` or `[good to have]`. **If the JD clearly
  asks for a skill that is not in the list, add it** in the "not in the list" boxes.
- A JD skill is **shown** when a visible resume line shows it, in any common spelling or synonym (ReactJS = React,
  ML = Machine Learning, k8s = Kubernetes, Postgres = PostgreSQL, "REST APIs" = "RESTful APIs"), in English or
  Hinglish. A project or job bullet counts; so does a skills-section line.
- It does **not** count when it appears **only** in a keyword dump (a block of 40+ keywords, a line naming 18+ skills,
  or one skill repeated 3+ times in a line) or only in hidden text (white or microscopic). A recruiter would not credit it.
- Everything else the JD asks for is **missing**.

## 3. Verdict

1. Any eligibility **fail** → **skip**.
2. Otherwise compute **required-skill coverage** = required skills shown ÷ required skills asked. Soft skills
   (communication, teamwork, English) are left out when the JD lists hard skills too.
   - coverage **≥ 60 %** and experience not `unclear` → **apply**
   - coverage **35–59 %**, or ≥ 60 % with experience `unclear` → **tweak resume first**: worth applying after the
     resume clearly shows the skills the candidate *actually has*, or after checking the experience question
   - coverage **< 35 %** → **skip**
3. Use judgement over the arithmetic when the JD clearly weighs one skill above the rest ("must know Flutter") or the
   parser's skill list is clearly off; write why in Notes. (Programmatic labels cannot do this; gold labels can.)

The cut-offs (60 / 35) were chosen after measuring the label mix under 70/40, 60/35 and 50/25
(`data/pairs_report.json → what_if_cutoffs`): 60/35 gives "apply" a real bar (about 4 of 7 required skills) without
letting a resume that shows 2 of 8 count as "tweak".

## 4. Score (0–100): always inside the verdict's band

| Band | Verdict | Meaning |
|---|---|---|
| 70–100 | apply | 90+: nearly every requirement shown with project or work evidence; 70: just meets the bar |
| 40–69 | tweak resume first | 60s: one or two gaps or one open question; 40s: several gaps |
| 21–39 | skip | same field, eligible, but too few of the required skills |
| 0–20 | skip | wrong field, or an eligibility check failed |

Rough guide inside a band: 80 % of the score from required coverage, 20 % from good-to-have coverage, minus about 5
per `unclear` check. The tool refuses a score outside the verdict's band.

## 5. "Why" (optional) and Notes

- **Why**: one plain sentence a candidate would understand, e.g. *"You show 5 of the 7 required skills, but the job
  needs 1+ year of full-time work and your resume shows internships only."* These are used as reference text for the
  model's one-sentence explanation.
- **Notes**: write one whenever you deviate from the arithmetic, add skills, or the case is ambiguous.

## 6. Using the label tool

```
uv run python label_tool.py gold       # label the 120 gold pairs  -> data/gold.jsonl
uv run python label_tool.py stats      # your labels vs the rubric
uv run python label_tool.py relabel    # later: blind re-label 20 gold pairs (consistency check)
uv run python label_tool.py audit      # blind-label 40 training pairs (checks the programmatic labels)
```

- **What is pre-filled**: only the JD skills the resume really contains are pre-ticked (from the resume generator's
  ground truth, never from a model or the rubric's verdict). Check them; untick or add where you disagree. The four
  eligibility checks, the verdict and the score start empty. **Suggest verdict & score** turns *your* ticks and
  checks into the verdict and score of sections 3–4; adjust them when your judgement differs (rule 3.3).
  Every saved label records `skills_prefilled: true`. (`relabel` mode is fully blind.) The "parser's reading" lines under the texts (experience / batch / degree / location of the JD,
  graduation / degrees / months / city of the resume) are reading aids from the same parser the model uses: check
  them against the text, do not trust them.
- **After you save**, the top of the next page shows what the rubric said for the pair you just labelled. Disagreeing
  is fine: your label is the truth. If you realise you made a mistake, use **Undo last**.
- **Progress is saved after every pair.** Close the app any time and start it again to continue.
- **Freeze check**: the first saved label records a fingerprint of the gold pairs in `data/gold_freeze.json`. If the
  data changes afterwards (someone reruns `gen_resumes` or `pairs`), the tool refuses to start. Do not rerun those
  scripts once labelling has started.
- Do not look at any model output while labelling. Gold labels are never trained on.

## 7. How the training labels differ

Training and validation pairs are labelled **programmatically** by applying sections 1–4 to the resume generator's
ground truth (the skills each resume really shows, months of work, graduation year, degree, city) and the parsed JD.
They follow this guide exactly but cannot use judgement (rule 3.3). Two checks on them are reported in the data card:
the agreement of the rubric with the hand-labelled gold set (`label_tool.py stats`), and a blind hand audit of 40
random training pairs (`label_tool.py audit`).
