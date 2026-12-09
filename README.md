# Rozgar Match

Reads a fresher's resume (PDF) and a job description and says, honestly, whether to apply.

**Live demo:** TODO `https://huggingface.co/spaces/<user>/rozgar-match` · **Model:** TODO `https://huggingface.co/<user>/rozgar-match-model`

```json
{
  "score": 74,
  "verdict": "apply",
  "matched": [{"skill": "React", "evidence": "Built a dashboard in React.js with Redux and REST APIs"}],
  "missing": ["TypeScript"],
  "eligible": {
    "experience": {"status": "pass", "reason": "The job does not ask for prior experience."},
    "batch":      {"status": "pass", "reason": "Job wants the 2025/2026 batch and you graduate in 2025."},
    "degree":     {"status": "pass", "reason": "Job accepts B.Tech/B.E., BCA; you have B.Tech/B.E.."},
    "location":   {"status": "unclear", "reason": "The job is in Pune and you are in Vadodara — apply only if you can relocate."}
  },
  "why": "Good fit: your resume shows 6 of the 7 skills this job asks for and you meet the basic eligibility, so go ahead and apply.",
  "confidence": {"apply": 0.71, "tweak resume first": 0.26, "skip": 0.03},
  "warnings": []
}
```

## How it works

```
resume PDF ──► text lines (white / 1-pt / off-page text dropped; two-column layouts split at the gutter)
                 │
JD text ─────► parsed requirements (skills: required vs good-to-have; experience, batch, degree, location)
                 │
                 ├─► skill evidence: a skill is "matched" only if a resume line literally contains one of its
                 │   aliases (ReactJS, React.js, ML, k8s…). The evidence IS that line → no invented matches.
                 │   Skills that appear only inside a keyword dump are not credited.
                 ├─► eligibility rules → pass / fail / unclear + a plain reason
                 └─► fine-tuned cross-encoder (MiniLM-L12, 33M params) → fit score from the full texts
                                   │
               hard gate: any eligibility "fail" → skip (confidence = gate precision measured on val)
               otherwise: logistic-regression fusion of {CE score, skill coverage, eligibility flags},
               temperature-scaled → P(apply / tweak / skip); score = 100·(P(apply) + ½·P(tweak))
```

**Why not a fine-tuned 8B LLM?** A free CPU Space has 2 vCPUs: generating ~300 JSON tokens with even a 1.5B model
takes 20–60 s, over the 10 s limit, and free-text generation can invent evidence. This pipeline answers in well under a
second on CPU, and every "matched" item points to a verbatim resume line. The trained model (the cross-encoder) handles
what rules can't: how well the whole resume fits the role, which drives ranking (NDCG) and the apply/tweak boundary.

## Results

All numbers on held-out sets never used in training (see *Leakage*). Gold = pairs labelled by hand following
[LABELLING_GUIDE.md](LABELLING_GUIDE.md). Brackets: 95 % CI from a bootstrap that resamples whole JDs.

<!-- RESULTS START -->
**Gold set** (100 hand-labelled pairs, 10 JDs; 95% CI from a JD-level bootstrap)

| System | NDCG@5 | Verdict macro-F1 | Missing P | Missing R | Elig. acc | ECE ↓ | Halluc. ↓ |
|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 0.936 [0.88, 0.98] | 0.937 [0.87, 0.99] | 0.997 [0.99, 1.00] | 1.000 [1.00, 1.00] | 0.958 [0.92, 0.99] | 0.018 [0.01, 0.03] | 0.000 [0.00, 0.00] |
| Ablation: ours without cross-encoder | 0.936 [0.88, 0.98] | 0.937 [0.87, 0.99] | 0.997 [0.99, 1.00] | 1.000 [1.00, 1.00] | 0.958 [0.92, 0.99] | 0.017 [0.01, 0.03] | 0.000 [0.00, 0.00] |
| TF-IDF cosine | 0.781 [0.70, 0.86] | 0.532 [0.42, 0.61] | n/a | n/a | n/a | 0.072 [0.03, 0.16] | n/a |
| Zero-shot embedding (bge-small-en-v1.5) | 0.687 [0.60, 0.78] | 0.400 [0.31, 0.48] | n/a | n/a | n/a | 0.069 [0.03, 0.17] | n/a |

**Gold, split by resume kind** (resumes built around this JD vs all others; verdict accuracy / macro-F1)

| System | built for this JD | all other resumes |
|---|---|---|
| Rozgar Match (ours) | 1.00 / 1.00 (n=17) | 0.94 / 0.93 (n=83) |
| Ablation: ours without cross-encoder | 1.00 / 1.00 (n=17) | 0.94 / 0.93 (n=83) |
| TF-IDF cosine | 0.29 / 0.31 (n=17) | 0.69 / 0.56 (n=83) |
| Zero-shot embedding (bge-small-en-v1.5) | 0.29 / 0.25 (n=17) | 0.64 / 0.32 (n=83) |

**Adversarial set** (32 pairs)

| System | NDCG@5 | Verdict macro-F1 | Missing P | Missing R | Elig. acc | ECE ↓ | Halluc. ↓ | Verdict acc |
|---|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 0.988 | 0.652 | 0.997 | 1.000 | 1.000 | 0.038 | 0.000 | 0.969 |
| Ablation: ours without cross-encoder | 0.988 | 0.636 | 0.997 | 1.000 | 1.000 | 0.050 | 0.000 | 0.938 |
| TF-IDF cosine | 0.897 | 0.342 | n/a | n/a | n/a | 0.109 | n/a | 0.406 |
| Zero-shot embedding (bge-small-en-v1.5) | 0.910 | 0.299 | n/a | n/a | n/a | 0.228 | n/a | 0.531 |

**Adversarial verdict accuracy by category**

| System | 2y_jd_vs_fresher | experience_only_dates | hidden_white_text | hinglish | keyword_stuffing | senior_vs_intern | synonyms | wrong_batch |
|---|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| Ablation: ours without cross-encoder | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| TF-IDF cosine | 0.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.000 | 0.500 | 0.250 |
| Zero-shot embedding (bge-small-en-v1.5) | 0.500 | 0.000 | 1.000 | 0.000 | 1.000 | 0.750 | 0.250 | 0.750 |

End-to-end latency (PDF → JSON, CPU, 2 threads, n=25): p50 0.45s, p95 0.55s, max 0.73s.

<!-- RESULTS END -->

**Metric definitions** — NDCG@5: per gold JD, rank its ~10 resumes by score; relevance = round(gold score / 25).
Verdict macro-F1 over the 3 verdicts. Missing P/R: micro-averaged over canonical skill names.
Eligibility accuracy: exact pass/fail/unclear match over 4 fields × pairs. ECE: 10-bin calibration of P(apply)
against gold verdict = apply (score-only baselines get an isotonic P(apply) fit on val, the same data our
calibration uses). Hallucination rate: share of "matched" items whose evidence is not verbatim resume text or whose
skill the gold label marks missing. "n/a" = the system does not produce that output.

**Read these numbers with care** (TODO: update after hand labelling):
- The training labels follow the same written rubric as the gold labels, and part of our model *is* that rubric
  (eligibility rules, skill coverage). On gold, the model is graded against human judgement, which deviates from
  the rubric on edge cases; that gap is the honest error. The ablation row shows what the trained cross-encoder adds.
- The adversarial expected labels were written by the same person who designed the defences. Rozgar's hidden set is
  the real test.
- Resumes are synthetic; real resumes are messier (tables, icons, scanned PDFs).

## Reproduce

```bash
git clone <this repo> && cd rozgar-match
uv sync
uv run python -m rozgar.reproduce          # checks data hashes, downloads the model, re-runs leakage + all evals
```
CPU is enough (≈5–10 min). The zero-shot LLM baseline needs a GPU and ~30 min, so its predictions are cached in
`results/preds/llm_*.jsonl`; add `--run-llm` to regenerate them. `--from-scratch` regenerates the synthetic data
from fixed seeds and retrains everything (GPU recommended; GPU non-determinism can move numbers in the 3rd decimal).

## Data

See [DATA_CARD.md](DATA_CARD.md).
- **JDs:** TODO N real entry-level JDs from public rozgarjobs.in pages (raw HTML snapshot in `data/raw_html/`, fetched TODO dates).
- **Resumes:** 260 synthetic resumes (+32 adversarial) from `rozgar/gen_resumes.py`; no real person's data.
- **Labels:** ~1,250 rubric-labelled train/val pairs; 110 hand-labelled gold pairs; 32 hand-reviewed adversarial pairs.
- **Adversarial set:** keyword stuffing, hidden white/1-pt text, synonyms, experience only as dates, "2+ years" vs
  fresher, wrong batch, Hinglish, senior vs intern (4 each).

## Leakage (rule 6)

1. **Group split:** each JD and each resume belongs to exactly one of train / val / gold / adversarial.
2. **Near-duplicate JDs** (a company re-posting a role: word-5-gram Jaccard ≥ 0.8) are clustered *before* the split;
   any training-side JD that near-duplicates a held-out JD is dropped (`data/splits.json`).
3. **Check:** `python -m rozgar.leakage` → ID overlap, lexical Jaccard of every held-out text against every
   training text, embedding cosine (bge-small), and a train-to-train control. Report: [results/leakage_report.md](results/leakage_report.md).

## Compute and cost

TODO fill from `models/rozgar-ce/training_info.json`:
- Training: laptop RTX 5050 (8 GB), cross-encoder 3 OOF folds + final ≈ TODO min; fusion < 1 min on CPU.
- LLM baseline inference: ≈ TODO min on the same GPU.
- Demo: Hugging Face Spaces free CPU (2 vCPU, 16 GB).
- **Total cost: ₹0** (TODO: add any API spend if an API LLM was used to help write synthetic data — none was used in the
  current generator, which is template-based).

## Use of AI tools

TODO keep accurate: Code was written with an AI coding assistant (Claude); I reviewed, ran and can explain every part.
No paid LLM API is called at inference. No API LLM was used to create training data (the resume generator is
template-based; labels are rubric-based or hand-made).

## Repo map

| Path | What |
|---|---|
| `rozgar/scrape.py` | polite scraper for public rozgarjobs.in job pages |
| `rozgar/gen_resumes.py` | synthetic resume generator + PDF rendering |
| `rozgar/pairs.py` | splits, pairing, rubric labels |
| `rozgar/adversarial.py` | adversarial set |
| `rozgar/leakage.py` | leakage checks |
| `rozgar/{taxonomy,skills,jd,resume,eligibility,features}.py` | parsing, evidence and rules |
| `rozgar/train_ce.py` | cross-encoder fine-tuning (with out-of-fold scores) |
| `rozgar/predict.py` | fusion, calibration, gate, inference (`Matcher`) |
| `rozgar/baselines.py`, `metrics.py`, `evaluate.py` | baselines, metrics, evaluation |
| `rozgar/reproduce.py` | the one command |
| `app.py`, `deploy_space.py` | demo and deployment |
| `label_tool.py` | hand-labelling UI |
| `MODEL_CARD.md`, `DATA_CARD.md`, `FAILURES.md`, `LABELLING_GUIDE.md` | docs |
