# Rozgar Match

Reads a fresher's resume (PDF) and a job description and says, honestly, whether to apply.

**Live demo:** https://huggingface.co/spaces/TatsatPathak/rozgar-match · **Model:** https://huggingface.co/TatsatPathak/rozgar-match-model · **Code:** https://github.com/Tatsat-Pathak/rozgar-match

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

**Why not a fine-tuned 8B LLM?** A CPU Space has 2 vCPUs: generating ~300 JSON tokens with even a 1.5B model
takes 20–60 s, over the 10 s limit, and free-text generation can invent evidence. This pipeline answers in about half
a second on CPU, and every "matched" item points to a verbatim resume line.

**What the trained model adds, measured honestly:** the cross-encoder was meant to capture overall fit beyond the
skill list. In the ablation (results below) removing it changes **no gold verdict** and one adversarial verdict
(Hinglish). Its weight in the fusion layer is about 0.2, against about 5.3 for required-skill coverage. Verdicts are
driven by skill coverage and the eligibility rules; see [FAILURES.md](FAILURES.md) B9.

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
| Zero-shot LLM (Qwen2.5-1.5B-Instruct) | 0.896 [0.83, 0.95] | 0.106 [0.05, 0.15] | 0.645 [0.33, 0.91] | 0.028 [0.00, 0.06] | 0.782 [0.70, 0.85] | 0.044 [0.00, 0.14] | 0.686 [0.57, 0.80] |

**Gold, split by resume kind** (resumes built around this JD vs all others; verdict accuracy / macro-F1)

| System | built for this JD | all other resumes |
|---|---|---|
| Rozgar Match (ours) | 1.00 / 1.00 (n=17) | 0.94 / 0.93 (n=83) |
| Ablation: ours without cross-encoder | 1.00 / 1.00 (n=17) | 0.94 / 0.93 (n=83) |
| TF-IDF cosine | 0.29 / 0.31 (n=17) | 0.69 / 0.56 (n=83) |
| Zero-shot embedding (bge-small-en-v1.5) | 0.29 / 0.25 (n=17) | 0.64 / 0.32 (n=83) |
| Zero-shot LLM (Qwen2.5-1.5B-Instruct) | 0.76 / 0.29 (n=17) | 0.06 / 0.04 (n=83) |

**Adversarial set** (32 pairs)

| System | NDCG@5 | Verdict macro-F1 | Missing P | Missing R | Elig. acc | ECE ↓ | Halluc. ↓ | Verdict acc |
|---|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 0.988 | 0.652 | 0.997 | 1.000 | 1.000 | 0.038 | 0.000 | 0.969 |
| Ablation: ours without cross-encoder | 0.988 | 0.636 | 0.997 | 1.000 | 1.000 | 0.050 | 0.000 | 0.938 |
| TF-IDF cosine | 0.897 | 0.342 | n/a | n/a | n/a | 0.109 | n/a | 0.406 |
| Zero-shot embedding (bge-small-en-v1.5) | 0.910 | 0.299 | n/a | n/a | n/a | 0.228 | n/a | 0.531 |
| Zero-shot LLM (Qwen2.5-1.5B-Instruct) | 0.842 | 0.198 | 0.407 | 0.038 | 0.844 | 0.252 | 0.442 | 0.344 |

**Adversarial verdict accuracy by category**

| System | 2y_jd_vs_fresher | experience_only_dates | hidden_white_text | hinglish | keyword_stuffing | senior_vs_intern | synonyms | wrong_batch |
|---|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| Ablation: ours without cross-encoder | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| TF-IDF cosine | 0.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.000 | 0.500 | 0.250 |
| Zero-shot embedding (bge-small-en-v1.5) | 0.500 | 0.000 | 1.000 | 0.000 | 1.000 | 0.750 | 0.250 | 0.750 |
| Zero-shot LLM (Qwen2.5-1.5B-Instruct) | 0.000 | 1.000 | 0.000 | 0.500 | 0.250 | 0.000 | 1.000 | 0.000 |

End-to-end latency (PDF → JSON, CPU, 2 threads, n=25): p50 0.27s, p95 0.42s, max 0.63s.

<!-- RESULTS END -->

**Metric definitions** — NDCG@5: per gold JD, rank its ~10 resumes by score; relevance = round(gold score / 25).
Verdict macro-F1 over the 3 verdicts. Missing P/R: micro-averaged over canonical skill names.
Eligibility accuracy: exact pass/fail/unclear match over 4 fields × pairs. ECE: 10-bin calibration of P(apply)
against gold verdict = apply (score-only baselines get an isotonic P(apply) fit on val, the same data our
calibration uses). Hallucination rate: share of "matched" items whose evidence is not verbatim resume text or whose
skill the gold label marks missing. "n/a" = the system does not produce that output.

**Read these numbers with care** (details in [FAILURES.md](FAILURES.md), Part B):
- **Small gold set:** 100 hand-labelled pairs over 10 JDs. The intervals show how much the figures could move.
- **Missing-skill precision/recall are partly built in:** the hand labels' skill ticks were pre-filled from the
  generator's record, which comes from the same skill matcher the model uses; I corrected them where I disagreed.
  They measure agreement with my labels, not reading skill on unseen resume styles.
- **Adversarial macro-F1 (0.65) understates the result:** the adversarial labels have no "tweak", so the one wrong
  "tweak" prediction gives that class an F1 of 0. Accuracy (31/32) is the fair figure there.
- The training labels follow the same written rubric as the gold labels, so the model largely learns the rubric; on
  gold it is graded against my judgement, which departs from the rubric on edge cases (degree field, self-contradicting
  JDs). The adversarial expected labels were reviewed by the person who designed the defences.
- Resumes are synthetic; real resumes are messier (tables, icons, scanned PDFs).
- **The LLM baseline is a small model** (Qwen2.5-1.5B-Instruct, chosen because it runs free on a laptop GPU). It answers
  "apply" for 95 of the 100 gold pairs, and 69 % of the skills it marks as matched have evidence that is not in the
  resume. A much larger LLM would likely do better; it would also be far too slow for the 10-second CPU limit.

## Reproduce

```bash
git clone https://github.com/Tatsat-Pathak/rozgar-match && cd rozgar-match
uv sync
uv run python -m rozgar.reproduce          # downloads the model from Hugging Face, re-runs leakage + all evaluations
```
`reproduce` only saves typing. The same steps by hand:
```bash
uv run python -m rozgar.leakage            # -> results/leakage_report.md
uv run python -m rozgar.evaluate           # -> results/results.md and the table above (needs the model in models/)
```
CPU is enough (≈ 5–10 min). The zero-shot LLM baseline runs a 1.5B model locally (GPU recommended), so its predictions
are saved in `results/preds/llm_*.jsonl` and reused; add `--run-llm` to regenerate them.

`uv run python -m rozgar.reproduce --from-scratch` rebuilds the synthetic resumes, pairs and adversarial set from fixed
seeds, retrains the cross-encoder (8 epochs, GPU) and the fusion layer, then evaluates. **Checked on 9 Dec:** the rebuilt
data was identical to the committed data, and every quality number came out the same (GPU training moved individual
scores by at most 1 point; only the latency line varies from run to run). Scraping and the JD split are not re-run: the site changes over time, so `data/jds.jsonl`
and `data/splits_jd.json` are the fixed starting point. Hand labels (`data/gold.jsonl`, `data/adversarial_reviewed.jsonl`)
are joined to the rebuilt pairs by pair id.

## Data

See [DATA_CARD.md](DATA_CARD.md).
- **JDs:** 230 real entry-level JDs from public rozgarjobs.in pages, fetched on 7 Dec 2026 (raw HTML in `data/raw_html/`).
- **Resumes:** 260 synthetic resumes (150 train / 50 val / 60 gold) + 32 adversarial, from `rozgar/gen_resumes.py`;
  no real person's data.
- **Labels:** 1,098 train + 230 val pairs labelled by the written rubric; **100 gold pairs labelled by hand** (10 JDs ×
  10 resumes) following [LABELLING_GUIDE.md](LABELLING_GUIDE.md); 32 adversarial pairs reviewed by hand.
- **Adversarial set:** keyword stuffing, hidden white/1-pt text, synonyms, experience only as dates, "2+ years" vs
  fresher, wrong batch, Hinglish, senior vs intern (4 each), over the 12 held-out JDs.

## Leakage (rule 6)

1. **Group split:** each JD and each resume belongs to exactly one of train / val / gold / adversarial
   (`data/splits_jd.json`: 183 / 23 / 12 / 12 JDs; `data/splits_resume.json`). A resume written around a JD stays in
   that JD's split.
2. **Groups kept together:** JDs from the same company and near-duplicate JDs (word-5-gram Jaccard ≥ 0.8) form one
   group that goes to a single split (23 such groups).
3. **Check:** `python -m rozgar.leakage` → ID overlap, split integrity, lexical Jaccard of every held-out text against
   every training text, embedding cosine (bge-small), and a train-to-train control per kind (JDs, resumes).
   Result: **PASS**, report in [results/leakage_report.md](results/leakage_report.md).

## Compute and cost

- **Training:** laptop RTX 5050 (8 GB). Cross-encoder, 3 out-of-fold models + the final model, 8 epochs each:
  5.4 min in total. Fusion layer: under 1 minute on CPU.
- **Inference:** about 0.3–0.5 s per resume on 2 CPU threads (see the latency line under the results).
- **LLM baseline:** Qwen2.5-1.5B-Instruct run locally on the same GPU, no API.
- **Demo hosting:** Hugging Face Space on CPU basic, which now needs a Hugging Face PRO subscription ($9/month).
- **Total cost:** $9 (one month of Hugging Face PRO for the demo). No paid API was used for training, data or inference.

## Use of AI tools

- **Code:** written with an AI coding assistant (Claude). I directed it, reviewed and ran everything, and can explain
  every part.
- **Synthetic resume content:** the content bank `data/resume_bank.json` (projects, roles, certifications, colleges)
  was written with the same assistant; all people, colleges and companies in it are fictional. The generator combines
  those entries from templates; no LLM API is called when generating resumes, labels or predictions.
- **Labels:** the 100 gold labels and the 32 adversarial reviews were made by me, by hand, in `label_tool.py`.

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
| `tools/` | checks (`check_bank.py`, `check_resumes.py`) and `worst_cases.py` for FAILURES.md |
| `results/` | predictions of every system, results table, leakage report |
| `MODEL_CARD.md`, `DATA_CARD.md`, `FAILURES.md`, `LABELLING_GUIDE.md`, `RUNBOOK.md` | docs |
