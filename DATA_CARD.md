# Data card — Rozgar Match

## Job descriptions (`data/jds.jsonl`, `data/raw_html/`)
- **Source:** public job pages on rozgarjobs.in (the site sets `index, follow`), entry-level roles only.
- **Collection:** `rozgar/scrape.py`, 1.5 s between requests, identifying User-Agent, TODO dates.
  Raw HTML is kept so parsing can be re-run without the network. Site-wide FAQ text is dropped.
- **Size:** TODO N JDs after de-duplication (exact text hash).
- **Fields:** title, quick facts (location, job type, experience, skills…), sections (what you will do / need,
  good to have, eligibility, pay).
- **Personal data:** none collected (no recruiter names or contacts are used).

## Resumes (`data/resumes/`, `data/adversarial/`)
- **260 synthetic resumes** from `rozgar/gen_resumes.py` (seed 7) + **32 adversarial** (seed 99).
- Built from word lists: invented names, colleges, companies; `@example.com` emails; `+91 00000 0xxxx` phones.
  **No real person's resume or personal details.**
- 17 role families; profiles: fresher 25 %, interned 55 %, junior (1–2.5 y) 12 %, senior (4–8 y) 8 %.
- Format variation: 4 date styles, 3 heading styles, 3 skills-section styles, synonyms, one/two-column PDF.
- Ground truth is stored with each resume (true skills, months worked, graduation year, degree, city).
- **Template-generated text is the biggest gap from real resumes.** No API LLM was used to write resume text. TODO keep accurate.

## Pairs and labels
| File | Pairs | Labels |
|---|---|---|
| `pairs_train.jsonl` | ~900 | rubric applied to generator truth (`pairs.py::weak_label`) |
| `pairs_val.jsonl` | ~200 | same; used for model selection, fusion temperature, baseline thresholds |
| `gold.jsonl` | 110 | **by hand** (TODO name), following LABELLING_GUIDE.md, 11 JDs × 10 resumes |
| `adversarial_reviewed.jsonl` | 32 | rubric, then reviewed by hand |
| `gold_relabel.jsonl` | 20 | blind relabel for intra-annotator agreement |
| `train_audit.jsonl` | 40 | hand check of rubric labels |

Pairing per JD: same role family (most), related family sharing ≥ 2 skills, random — so every JD has strong,
borderline and weak candidates.

**Label distribution, agreement numbers:** see README / `results/results.json` → `label_quality`, `set_sizes`.

## Splits
Group split by JD and by resume (`data/splits.json`): gold 11 JDs / 60 resumes, adversarial 8 JDs / 32 new resumes,
val 20 JDs / 30 resumes, train the rest. Near-duplicate JDs are clustered before splitting.

## Known biases
- Role families and skills reflect the taxonomy author's view of the Indian entry-level market.
- Synthetic resumes are cleaner and more uniform than real ones.
- Gold labels come from one annotator.
