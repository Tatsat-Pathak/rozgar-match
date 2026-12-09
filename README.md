<div align="center">

# 🧭 Rozgar Match

**Should this fresher apply?** Drop in a resume PDF and a job description; get an honest verdict,<br>
the evidence behind every skill, and four eligibility checks, in under a second on a CPU.

[![Live demo](https://img.shields.io/badge/🤗_Live_demo-Hugging_Face_Space-ffcc00)](https://huggingface.co/spaces/TatsatPathak/rozgar-match)
[![Model](https://img.shields.io/badge/🤗_Model-rozgar--match--model-ff9d00)](https://huggingface.co/TatsatPathak/rozgar-match-model)
![Verdict macro-F1](https://img.shields.io/badge/gold_verdict_macro--F1-0.94-2ea44f)
![Hallucinated skills](https://img.shields.io/badge/hallucinated_skills-0%25-2ea44f)
![CPU latency](https://img.shields.io/badge/CPU_latency-~0.3_s-blue)

</div>

---

## ✨ At a glance

| | |
|---|---|
| 🎯 **Verdicts** | **95 of 100** hand-labelled pairs right, on 10 real JDs the model never saw (macro-F1 **0.94**) |
| 🛡️ **Tricks** | **31 of 32** adversarial resumes handled: keyword stuffing, hidden white text, Hinglish, wrong batch… |
| 🔍 **Evidence** | every matched skill points to the exact resume line it came from: **0 %** invented skills |
| ⚡ **Speed** | about **0.3 s** per resume on 2 CPU threads (the limit was 10 s) |
| 🔒 **Leakage** | every JD and resume sits in exactly one split; the leakage check **passes** |

```mermaid
xychart-beta
    title "Verdict macro-F1 on 100 hand-labelled pairs (higher is better)"
    x-axis ["Rozgar Match", "TF-IDF", "Embedding", "Zero-shot LLM 1.5B"]
    y-axis "macro-F1" 0 --> 1
    bar [0.94, 0.53, 0.40, 0.11]
```

## 🎬 What you get

Upload `R0247.pdf` (a synthetic backend developer) and paste a real *Backend Engineer* JD from rozgarjobs.in:

> ### ✅ Apply · score 100 / 100
> Good fit: your resume shows 9 of the 11 skills this job asks for and you meet the basic eligibility, so go ahead and apply.
>
> **Skills your resume shows (9)**, each with its evidence:
> - **Docker** — "Moved hard-coded configuration to environment variables and containerised the service with Docker…" · *project, job or certificate*
> - **Go** — "Developed a chat server in Golang using WebSockets with rooms, typing indicators and read receipts" · *project, job or certificate*
> - **Python** — "Languages: SQL, Go, Python, Bash, Java" · *skills list*
> - … 6 more
>
> **Missing (2):** Distributed Systems, GCP
>
> **Eligibility:** ✅ Experience: needs 1 year, the resume shows about 1.3 years · ✅ Batch · ✅ Degree · ✅ Location: can relocate to Bengaluru

Hand it a resume with the job's skills hidden in white text and it says **⛔ Skip**, shows you the hidden text, and
names the 15 hidden skills it refused to credit.

<details>
<summary><b>The full JSON for the example above</b></summary>

```json
{
  "score": 100,
  "verdict": "apply",
  "matched": [
    {"skill": "AWS", "evidence": "Deployed services on AWS and reduced the monthly infrastructure cost by 18% by right-sizing instances and removing idle"},
    {"skill": "Azure", "evidence": "Microsoft Certified: Azure Fundamentals (AZ-900) - Microsoft (2026)"},
    {"skill": "Docker", "evidence": "Moved hard-coded configuration to environment variables and containerised the service with Docker, so new developers"},
    {"skill": "Go", "evidence": "Developed a chat server in Golang using WebSockets with rooms, typing indicators and read receipts"},
    {"skill": "Java", "evidence": "Java Developer Intern | Greenmint Labs | June 2024 - September 2024"},
    {"skill": "Kubernetes", "evidence": "Cloud & Tools: Power Platform, AWS, Kubernetes, Containers, Azure, Kafka"},
    {"skill": "Machine Learning", "evidence": "Algorithms, Machine Learning, Debugging"},
    {"skill": "Node.js", "evidence": "Fixed 15+ production bugs in a Node.js service through debugging with logs and reproducing each issue locally before"},
    {"skill": "Python", "evidence": "Languages: SQL, Go, Python, Bash, Java"}
  ],
  "missing": ["Distributed Systems", "GCP"],
  "eligible": {
    "experience": {"status": "pass", "reason": "Needs 1.0 years; your resume shows about 1.3 years of full-time work."},
    "batch":      {"status": "pass", "reason": "The job does not restrict graduation year."},
    "degree":     {"status": "pass", "reason": "The job does not ask for a specific degree."},
    "location":   {"status": "pass", "reason": "The job is in Bengaluru, Mumbai; your resume says you can relocate."}
  },
  "why": "Good fit: your resume shows 9 of the 11 skills this job asks for and you meet the basic eligibility, so go ahead and apply.",
  "confidence": {"apply": 0.999, "tweak resume first": 0.001, "skip": 0.0},
  "warnings": []
}
```
This is the model's real output for gold pair `319__R0247` (`results/preds/rozgar_match_gold.jsonl`).
</details>

## ⚙️ How it works

```mermaid
flowchart LR
    PDF["📄 Resume PDF"] --> R["Read text<br/>hidden / 1-pt text set aside<br/>two-column layouts split"]
    JD["📋 Job description"] --> J["Parse requirements<br/>skills · experience · batch<br/>degree · location"]
    R --> S["Skill evidence<br/>a skill counts only if a resume line contains it<br/>(keyword dumps don't count)"]
    J --> S
    R --> E["Eligibility rules<br/>pass / fail / unclear + reason"]
    J --> E
    R --> C["Cross-encoder<br/>MiniLM-L12, fine-tuned"]
    J --> C
    E -->|any fail| G["⛔ Skip"]
    S --> F["Calibrated fusion<br/>logistic regression"]
    E --> F
    C --> F
    F --> V["✅ Apply · ✏️ Tweak · ⛔ Skip<br/>+ score, evidence, reasons"]
```

- **Evidence, not guesses.** A skill is "matched" only when a resume line literally contains it or one of its aliases
  (ReactJS, k8s, ML…), and that line is returned as the evidence. When a skill appears in both a project and the
  skills list, the project or job line is preferred. Keyword dumps and hidden text are never evidence.
- **Eligibility with reasons.** Experience (from the dates, not just "X years" claims), batch, degree and location
  each get pass / fail / unclear and a plain sentence. Any fail means skip.
- **Calibrated verdict.** A logistic regression combines skill coverage, the eligibility flags and the
  cross-encoder score; its probabilities are temperature-scaled on the validation split.

> [!NOTE]
> **Why not a fine-tuned LLM?** A CPU Space has 2 vCPUs: generating ~300 JSON tokens with even a 1.5B model takes
> 20–60 s, over the 10 s limit, and free text can invent evidence. The zero-shot 1.5B LLM baseline below shows both
> problems: it says "apply" to 95 of 100 pairs, and the evidence for 69 % of its skills is not in the resume.

> [!IMPORTANT]
> **What the trained model adds, measured honestly:** the cross-encoder was meant to capture overall fit beyond the
> skill list. In the ablation, removing it changes **no gold verdict** and one adversarial verdict (Hinglish). Its
> weight in the fusion layer is about 0.2, against about 5.3 for required-skill coverage, so verdicts are driven by
> skill coverage and the eligibility rules. See [FAILURES.md](FAILURES.md) B9.

## 📊 Results

All numbers are on held-out sets never used in training. **Gold** = 100 pairs I labelled by hand following
[LABELLING_GUIDE.md](LABELLING_GUIDE.md). Brackets: 95 % CI from a bootstrap that resamples whole JDs.
This block is written by `rozgar.evaluate`.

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

<details>
<summary><b>What each metric means</b></summary>

- **NDCG@5:** per gold JD, rank its ~10 resumes by score; relevance = round(gold score / 25).
- **Verdict macro-F1:** F1 averaged over the 3 verdicts (apply, tweak, skip).
- **Missing P / R:** precision and recall of the missing-skill list, micro-averaged over canonical skill names.
- **Elig. acc:** exact pass / fail / unclear match over the 4 checks of every pair.
- **ECE:** 10-bin calibration error of P(apply) against gold verdict = apply. Score-only baselines get an isotonic
  P(apply) fitted on val, the same data our calibration uses.
- **Halluc.:** share of "matched" items whose evidence is not verbatim resume text, or whose skill the gold label
  marks missing.
- **n/a:** the system does not produce that output.
</details>

> [!WARNING]
> **Read these numbers with care** (every wrong verdict is explained in [FAILURES.md](FAILURES.md), Part B):
> - **Small gold set:** 100 pairs over 10 JDs; the intervals show how much the figures could move.
> - **Missing-skill precision / recall are partly built in:** my skill ticks were pre-filled from the generator's
>   record, which comes from the same skill matcher the model uses, and corrected where I disagreed. They measure
>   agreement with my labels, not skill-reading on unseen resume styles.
> - **Adversarial macro-F1 (0.65) understates the result:** those labels contain no "tweak", so the one wrong "tweak"
>   prediction gives that class an F1 of 0. Accuracy (31 / 32) is the fair figure.
> - **The model largely learns the rubric:** training labels follow the same written rules as the gold labels; on
>   gold it is graded against my judgement, which departs from the rules on edge cases (degree field,
>   self-contradicting JDs). The adversarial labels were reviewed by the person who built the defences.
> - **The LLM baseline is small** (Qwen2.5-1.5B-Instruct, free on a laptop GPU). A much larger LLM would likely do
>   better, and would also be far too slow for the 10-second CPU limit.
> - **Resumes are synthetic;** real ones are messier (tables, icons, scanned PDFs).

## 🔁 Reproduce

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
CPU is enough (≈ 5–10 min). The LLM baseline's answers are saved in `results/preds/llm_*.jsonl` and reused; add
`--run-llm` to regenerate them (GPU recommended, ≈ 50 min).

**From scratch:** `uv run python -m rozgar.reproduce --from-scratch` rebuilds the synthetic resumes, pairs and
adversarial set from fixed seeds, retrains the cross-encoder (8 epochs, GPU) and the fusion layer, then evaluates.
**Checked on 9 Dec:** the rebuilt data was identical to the committed data and every quality number came out the
same (GPU training moved individual scores by at most 1 point). Scraping and the JD split are not re-run, since the
site changes over time; hand labels are joined to the rebuilt pairs by pair id.

## 🗂️ Data

| | |
|---|---|
| **JDs** | 230 real entry-level JDs from public rozgarjobs.in pages, fetched 7 Dec 2026 (raw HTML in `data/raw_html/`) |
| **Resumes** | 260 synthetic PDFs (150 train / 50 val / 60 gold) + 32 adversarial; no real person's data |
| **Rubric labels** | 1,098 train + 230 val pairs, labelled by the written rules |
| **Hand labels** | **100 gold pairs** (10 JDs × 10 resumes) following [LABELLING_GUIDE.md](LABELLING_GUIDE.md); 32 adversarial pairs reviewed |
| **Adversarial** | keyword stuffing · hidden white / 1-pt text · synonyms · experience only as dates · "2+ years" vs fresher · wrong batch · Hinglish · senior vs intern (4 each, on the 12 held-out JDs) |

Details in [DATA_CARD.md](DATA_CARD.md).

## 🔒 Leakage

1. **Group split:** each JD and each resume belongs to exactly one of train / val / gold / adversarial
   (`data/splits_jd.json`: 183 / 23 / 12 / 12 JDs; `data/splits_resume.json`). A resume written around a JD stays in
   that JD's split.
2. **Groups kept together:** JDs from the same company and near-duplicate JDs (word-5-gram Jaccard ≥ 0.8) go to a
   single split (23 groups).
3. **Check:** `python -m rozgar.leakage` tests ID overlap, split integrity, word overlap of every held-out text with
   every training text, embedding similarity, and compares against training-to-training similarity.
   Result: **PASS** ([report](results/leakage_report.md)).

## 💰 Compute and cost

| | |
|---|---|
| **Training** | laptop RTX 5050 (8 GB): cross-encoder, 3 out-of-fold models + the final one, 8 epochs each, **5.4 min**; fusion layer under 1 min on CPU |
| **Inference** | about 0.3–0.5 s per resume on 2 CPU threads |
| **LLM baseline** | Qwen2.5-1.5B-Instruct run locally on the same GPU, no API |
| **Demo** | Hugging Face Space, CPU basic (needs Hugging Face PRO, $9 / month) |
| **Total** | **$9**; no paid API for training, data or inference |

## 🤖 Use of AI tools

- **Code:** written with an AI coding assistant (Claude). I directed it, reviewed and ran everything, and can explain
  every part.
- **Synthetic resume content:** the content bank `data/resume_bank.json` (projects, roles, certifications, colleges)
  was written with the same assistant; every person, college and company in it is fictional. The generator combines
  those entries from templates; no LLM API is called when generating resumes, labels or predictions.
- **Labels:** the 100 gold labels and the 32 adversarial reviews were made by me, by hand, in `label_tool.py`.

## 📚 Docs

[MODEL_CARD](MODEL_CARD.md) · [DATA_CARD](DATA_CARD.md) · [FAILURES](FAILURES.md) ·
[LABELLING_GUIDE](LABELLING_GUIDE.md) · [RUNBOOK](RUNBOOK.md)

<details>
<summary><b>Repo map</b></summary>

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
| `results/` | predictions of every system, results tables, leakage report |
</details>
