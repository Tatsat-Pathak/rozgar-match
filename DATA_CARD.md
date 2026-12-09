# Data card — Rozgar Match

## Job descriptions (`data/jds.jsonl`, `data/raw_html/`)
- **Source:** public job pages on rozgarjobs.in (the site sets `index, follow`), entry-level roles only, found
  through the site's `sitemap.xml` (282 job URLs).
- **Collection:** `rozgar/scrape.py` on 7 Dec 2026 (00:32–00:38 IST), one request every 1.5 s, identifying
  User-Agent (`data/scrape_log.json`). Raw HTML is kept so parsing can be re-run without the network. Site-wide FAQ
  text is dropped.
- **Size:** 230 JDs after removing pages that state no skills or requirements and exact duplicates.
- **Fields:** title, quick facts (location, job type, experience, skills…), sections (what you will do / need,
  good to have, eligibility, pay).
- **Personal data:** none collected (no recruiter names or contacts are used).

## Resumes (`data/resumes/`, `data/adversarial/`)
- **260 synthetic resumes** from `rozgar/gen_resumes.py` (seed 7): 150 train, 50 val, 60 gold. 109 of them are
  written around a JD of their own split, so every JD has real contenders.
- **32 adversarial resumes** from `rozgar/adversarial.py` (seed 99), new ids A0001–A0032.
- **Content:** a content bank, `data/resume_bank.json` (541 entries over 17 role families: projects, roles,
  certifications, achievements, colleges), **written with an AI assistant (Claude)** for this project. Each entry lists
  the exact skills its text shows; `tools/check_bank.py` checks every entry. The generator combines entries with
  invented names, `@example.com` emails and `+91 00000 0xxxx` phones. **No real person's resume or personal details.**
  No LLM API is called at generation time.
- **Profiles:** 55 freshers, 119 with internships only, 73 with some full-time work (under 3 years), 13 with
  3+ years.
- **Format variation:** date styles, heading styles, skills-section styles, synonyms, one- and two-column PDFs (50
  two-column).
- **Ground truth** is stored with each resume (skills its text shows, months worked, graduation year, degree, city).
  `tools/check_resumes.py` confirms the parser reads every field and skill back from the PDFs.

## Pairs and labels
| File | Pairs | Labels |
|---|---|---|
| `pairs_train.jsonl` | 1,098 | written rubric applied to generator truth (`pairs.py::weak_label`) |
| `pairs_val.jsonl` | 230 | same; used for model selection, fusion temperature and baseline thresholds |
| `gold_candidates.jsonl` | 120 | 12 JDs × 10 resumes prepared for hand labelling, frozen by `gold_freeze.json` |
| `gold.jsonl` | 100 | **by hand** (Tatsat Pathak) following LABELLING_GUIDE.md: the first 10 JDs × 10 resumes |
| `adversarial.jsonl` | 32 | rubric expected labels |
| `adversarial_reviewed.jsonl` | 32 | the same pairs, reviewed and corrected by hand |

Rubric cut-offs: apply when ≥ 60 % of required skills are shown, tweak at 35–59 %, skip below 35 %; any failed
eligibility check means skip. In the gold labels, skill ticks were pre-filled from the generator's record and
corrected by hand; eligibility, verdict and score were set blind.

Pairing per JD: same role family (most), a related family sharing ≥ 2 skills, and random, so every JD has strong,
borderline and weak candidates.

## Splits
Group split by JD (`data/splits_jd.json`: train 183, val 23, gold 12, adversarial 12) and by resume
(`data/splits_resume.json`). JDs from the same company and near-duplicate JDs are kept in one split (23 groups).
`python -m rozgar.leakage` checks the split: report in `results/leakage_report.md` (PASS).

## Known biases and noise
- Role families and skills reflect the taxonomy author's view of the Indian entry-level market.
- Synthetic resumes are cleaner and more uniform than real ones; the Hinglish template is thinner than real Hinglish
  resumes.
- **Label noise in training:** the rubric checks the degree level, not the field of study. 53 training pairs are
  affected and 13 of them would get a different verdict by hand (about 1.2 %); validation is unaffected.
- Gold labels come from one annotator.
