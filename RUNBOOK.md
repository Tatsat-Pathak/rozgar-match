# Runbook — 3 days to submission (deadline 9 Dec, 23:59)

Everything runs on your laptop (RTX 5050). Commands assume the repo root.

## Day 1 — Sun night / Mon 7 Dec: data
```bash
uv sync                                        # installs torch cu128 for the 50-series GPU
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

uv run python -m rozgar.scrape --max 220       # ~10 min at 1.5 s/request; resumable
```
**Check the scraper before going further:** open `data/jds.jsonl`, look at 3 records. `facts` should hold
Location / Job type / Experience / Skills, and `sections` should hold "What you need", "Eligibility" etc.
If a field is empty, the page HTML differs from what the parser expects: fix `parse_job()` and run
`uv run python -m rozgar.scrape --reparse` (no re-download needed; raw HTML is saved).
Or send me one file from `data/raw_html/` and I'll adjust the parser.
You need **≥ 150** JDs. If the site has fewer live, run the scraper again tomorrow (it appends).

```bash
uv run python -m rozgar.gen_resumes --n 260 --seed 7
uv run python -m rozgar.pairs                  # splits + ~900 train / 200 val rubric labels + 110 gold candidates
uv run python -m rozgar.adversarial            # 32 adversarial pairs
uv run python -m rozgar.leakage                # must say PASS
```
⚠️ **After you start hand-labelling, do not re-run `pairs.py` or `adversarial.py`** (gold pair ids must stay stable).
Freeze the data: `uv run python -m rozgar.reproduce --write-manifest` and commit.

## Day 2 — Tue 8 Dec: labels + training (labelling is the long pole, ~3–4 h)
Start training in one terminal while you label in another.
```bash
uv run python -m rozgar.train_ce               # 3 OOF folds + final model, ~10-15 min on the 5050
uv run python -m rozgar.predict fit            # fusion + temperature + gate
uv run python label_tool.py gold               # 110 pairs, follow LABELLING_GUIDE.md; resumable
uv run python label_tool.py adv                # review 32 adversarial expected labels
uv run python label_tool.py audit              # 40 train pairs (~20 min)
# evening, a few hours after gold:
uv run python label_tool.py relabel            # 20 blind relabels for intra-annotator agreement
uv run python -m rozgar.evaluate --run-llm     # all systems; LLM baseline ~20-30 min on GPU
```
Then deploy:
```bash
huggingface-cli login
uv run python deploy_space.py --user <hf-username> --repo-url https://github.com/<you>/rozgar-match
```
Set `ROZGAR_HF_MODEL=<hf-username>/rozgar-match-model` default in `rozgar/reproduce.py`, and in GitHub repo
Settings → Variables add `SPACE_URL=https://<hf-username>-rozgar-match.hf.space` so the keep-alive pings it.

## Day 3 — Wed 9 Dec: write-up + recording
1. Fresh clone → `uv sync` → `uv run python -m rozgar.reproduce` → numbers must match README. (This is the test they'll run.)
2. Fill `FAILURES.md` from `results/preds/rozgar_match_gold.jsonl` (worst 5 = verdict wrong with highest confidence, or largest |score − gold|). `uv run python tools/worst_cases.py` lists them.
3. Fill the TODOs in README / MODEL_CARD / DATA_CARD (compute, any API used for data, numbers).
4. Test the Space with 3 PDFs (one two-column, one Hinglish), time it on phone network.
5. Record 3 min: demo (upload → JSON, point at evidence lines and eligibility reasons, show a stuffing PDF) → repo (README table, leakage report, one-command reproduce) → FAILURES.md.
6. Submit before 23:59. Then don't push breaking changes to the Space until 20 Dec.

## Be ready to explain in the call
- Why a pipeline and not a fine-tuned LLM (10 s CPU limit; evidence must be verbatim → zero hallucination by construction).
- Why fusion is fit on train with **out-of-fold** CE scores and temperature on val.
- Why the hard eligibility gate, and how its confidence is set (gate precision on val).
- Why provisional (rubric) labels give near-perfect numbers and hand labels don't — the circularity.
- How leakage was checked (group split, near-duplicate clustering before the split, Jaccard + embedding, train-to-train control).
