# Model card — Rozgar Match

## Summary
A hybrid system that scores a (resume, job description) pair for Indian freshers and returns a verdict
(apply / tweak resume first / skip), matched skills with verbatim evidence, missing skills, four eligibility checks
and a one-line reason. Trained component: a fine-tuned cross-encoder plus a logistic-regression fusion layer.

## Components
| Part | Details |
|---|---|
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-12-v2` (33M params) fine-tuned to regress the rubric score (BCE on score/100). Input: compact JD (title, facts, requirement sections) + resume text, 512 tokens. 4 epochs, lr 3e-5, batch 16, AdamW, linear warm-up 10 %, fp16, seed 42; best epoch by val Spearman. |
| Out-of-fold scores | 3 extra CE models trained on JD-grouped folds of train give unbiased CE scores for fitting the fusion layer. |
| Fusion | Multinomial logistic regression over 11 features (CE score, required/contextual/all skill coverage, #required skills, eligibility fail/unclear flags). Fit on train (OOF CE). Temperature fit on val (NLL). |
| Gate | Any eligibility `fail` → skip, with P(skip) = gate precision on val (Laplace-smoothed, ≤ 0.99). |
| Rules | Skill taxonomy (124 skills, 340 aliases), JD and resume parsers, eligibility rules — see `rozgar/`. |

## Intended use
Advice for freshers on whether to apply to entry-level Indian roles, and ranking resumes per JD. Not for
automatically rejecting candidates. The score is a fit estimate, not a hiring probability.

## Evaluation
See README results table (gold and adversarial sets, with baselines, CIs and an ablation without the CE).

## Known limitations
- Skills outside the taxonomy are invisible to both "matched" and "missing" (hurts missing-skill recall).
- Trained on synthetic resumes; real resumes with tables, icons, images or scanned pages will parse worse (no OCR).
- English-only cross-encoder; Hinglish relies on the rules (aliases and dates still work).
- Training labels come from a rubric, so the CE learns the rubric's view of fit, not recruiters' revealed preferences.
- "Present" in date ranges uses today's date in the demo, 1 Dec 2026 in the evaluation.
- Location rules never say `fail` unless a JD explicitly restricts candidates.
- Over-qualification rule (≥ 3 years full-time vs intern/fresher role) is a policy choice.

## Ethical considerations
The system never uses name, gender, college prestige or photo as features. Synthetic names are only decoration.
Eligibility reasons are shown so a user can contest them.
