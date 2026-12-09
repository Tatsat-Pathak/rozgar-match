# Model card — Rozgar Match

## Summary
A hybrid system that scores a (resume, job description) pair for Indian freshers and returns a verdict
(apply / tweak resume first / skip), matched skills with verbatim evidence, missing skills, four eligibility checks
and a one-line reason. Trained component: a fine-tuned cross-encoder plus a logistic-regression fusion layer.

## Components
| Part | Details |
|---|---|
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-12-v2` (33M params) fine-tuned to regress the rubric score (BCE on score/100). Input: compact JD (title, facts, requirement sections) + resume text, 512 tokens. 8 epochs, lr 3e-5, batch 16, AdamW, linear warm-up 10 %, fp16, seed 42; best epoch by val Spearman (0.55). Trained on 1,098 rubric-labelled pairs in 5.4 min on an RTX 5050 laptop GPU. |
| Out-of-fold scores | 3 extra CE models trained on JD-grouped folds of train give unbiased CE scores for fitting the fusion layer. |
| Fusion | Multinomial logistic regression over 11 features (CE score, required/contextual/all skill coverage, #required skills, eligibility fail/unclear flags). Fit on train (OOF CE). Temperature fit on val (NLL). |
| Gate | Any eligibility `fail` → skip, with P(skip) = gate precision on val (Laplace-smoothed, ≤ 0.99). |
| Rules | Skill taxonomy (149 skills, about 430 aliases), JD and resume parsers, eligibility rules — see `rozgar/`. Skills named in a JD's Skills field but not in the taxonomy are matched by exact phrase. |

## Intended use
Advice for freshers on whether to apply to entry-level Indian roles, and ranking resumes per JD. Not for
automatically rejecting candidates. The score is a fit estimate, not a hiring probability.

## Evaluation
On 100 hand-labelled gold pairs (10 unseen JDs): 95 % of verdicts right, verdict macro-F1 0.94 (95 % CI 0.87–0.99),
NDCG@5 0.94, eligibility accuracy 0.96, no hallucinated skills. On 32 adversarial pairs: 31 of 32 verdicts right.
TF-IDF and a zero-shot embedding model reach a gold macro-F1 of 0.53 and 0.40. Full table, baselines and the ablation
in the README; every wrong verdict is explained in FAILURES.md Part B.

**What the trained part contributes:** removing the cross-encoder leaves every gold verdict unchanged and costs one
adversarial verdict. The fusion layer weights required-skill coverage about 25 times more than the cross-encoder
score, so in practice the verdict comes from skill coverage and the eligibility rules.

## Known limitations
- Skills outside the taxonomy are matched only by the JD's exact wording; a different spelling is missed.
- A specific skill does not imply the general one (MySQL/PostgreSQL do not count as SQL).
- Degree: the level is checked, the field of study and "or equivalent" are not.
- When an eligibility check is misread, the gate gives a confident skip (0.98).
- Trained on synthetic resumes; real resumes with tables, icons, images or scanned pages will parse worse (no OCR).
- English-only cross-encoder; Hinglish relies on the rules (aliases and dates still work).
- Training labels come from a rubric, so the CE learns the rubric's view of fit, not recruiters' revealed preferences.
- "Present" in date ranges uses today's date in the demo, 1 Dec 2026 in the evaluation.
- Location rules never say `fail` unless a JD explicitly restricts candidates.
- Over-qualification rule (≥ 3 years full-time vs intern/fresher role) is a policy choice.

## Ethical considerations
The system never uses name, gender, college prestige or photo as features. Synthetic names are only decoration.
Eligibility reasons are shown so a user can contest them.
