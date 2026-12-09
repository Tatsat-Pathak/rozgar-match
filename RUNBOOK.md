# Runbook — Rozgar Match

How to run every part of the project. Commands assume the repo root and [uv](https://docs.astral.sh/uv/).
Training used a laptop RTX 5050 (8 GB); everything except training and the LLM baseline runs on CPU.

## Set up
```bash
uv sync                                        # torch with CUDA 12.8 wheels on Windows/Linux (RTX 50-series)
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Check the results (what a reviewer runs)
```bash
uv run python -m rozgar.reproduce              # downloads the model from Hugging Face, then leakage + evaluation
# or step by step (model must be in models/):
uv run python -m rozgar.leakage                # -> results/leakage_report.md, must say PASS
uv run python -m rozgar.evaluate               # -> results/results.md, results/preds/, README table
uv run python -m rozgar.evaluate --run-llm     # also re-run the zero-shot LLM baseline (GPU recommended)
uv run python tools/worst_cases.py --n 6       # the model's worst gold mistakes (FAILURES.md Part B)
```

## Rebuild everything from scratch
```bash
uv run python -m rozgar.reproduce --from-scratch
```
Runs, in order: `gen_resumes --n 260 --seed 7` → `pairs` → `adversarial` → `train_ce --epochs 8` → `predict fit`
→ `leakage` → `evaluate`. About 10 minutes with a GPU. It overwrites `models/` and the resume PDFs (same content,
new timestamps inside), so back up `models/` first if you want to keep the released model, and restore the committed
PDFs afterwards with `git checkout -- data/resumes/pdf data/adversarial/pdf`.

The JDs are not re-scraped (`uv run python -m rozgar.scrape` would fetch today's site, which has changed); the JD split
(`rozgar/split_jds.py`) is fixed in `data/splits_jd.json`.

## Data checks
```bash
uv run python tools/check_bank.py              # every content-bank entry shows exactly the skills it lists
uv run python tools/check_resumes.py           # the parser reads every field and skill back from the PDFs
```

## Hand labelling
```bash
uv run python label_tool.py gold               # gold pairs -> data/gold.jsonl (rules in LABELLING_GUIDE.md)
uv run python label_tool.py adv                # adversarial review -> data/adversarial_reviewed.jsonl
uv run python label_tool.py stats              # rubric-vs-hand agreement
```
Do not re-run `pairs.py` with different settings after labelling: gold pair ids must stay stable
(`data/gold_freeze.json` checks this).

## Demo
```bash
uv run python app.py                           # local, http://127.0.0.1:7860
uv run huggingface-cli login                   # once, with a write token
uv run python deploy_space.py --user TatsatPathak --repo-url https://github.com/Tatsat-Pathak/rozgar-match
```
`deploy_space.py` uploads the model to `TatsatPathak/rozgar-match-model` (free) and the app to the Space
`TatsatPathak/rozgar-match`. Since 2026, Gradio Spaces on CPU basic need a Hugging Face PRO account.
The GitHub workflow `.github/workflows/keepalive.yml` pings the Space every 3 hours so it does not sleep; it reads
the repo variable `SPACE_URL` (`https://tatsatpathak-rozgar-match.hf.space`).
