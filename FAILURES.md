# Where my model fails

TODO: fill after evaluating on the hand-labelled gold set. Run `uv run python tools/worst_cases.py --n 15`,
pick the 5 worst (wrong verdict with high confidence first), and for each write what happened and *why*
(the component at fault) — not just "the model was wrong".

## 1. TODO pair id — gold `…`, predicted `…` (confidence …)
**What happened:**
**Why:** (e.g. taxonomy has no alias for X / JD said "freshers" but body said 1 year / date range wrapped across columns / CE over-weighted …)
**Fix I would make:**

## 2.
## 3.
## 4.
## 5.

## Systematic weaknesses (beyond the top 5)
- Skills not in the taxonomy are neither matched nor missing.
- Scanned / image-only PDFs produce no text (no OCR).
- Hinglish: rules work, cross-encoder is English-only.
- Location is never `fail`, by design.
