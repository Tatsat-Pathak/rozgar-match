# Where my model fails

Two parts. **Part A** lists the weaknesses found while building and hand-labelling: each is a property of a
specific component, with the reason and the fix I would make. **Part B** (from the final evaluation) lists every
wrong verdict on the hand-labelled gold and adversarial sets, with the model's confidence and the cause, so the
claims in Part A are backed by real cases.

---

## Part A: known weaknesses (found while building and labelling)

### 1. Upper experience limits are treated as soft
- **What happens:** a JD asking for "1–3 years" and a resume with 7 years of full-time work gets experience
  **pass**. The only over-qualification rule is for internship and fresher roles (JD maximum ≤ 2 years), where 3+
  years of full-time work fails.
- **Why:** a deliberate rule (`eligibility.py::check_experience`, LABELLING_GUIDE §1). In Indian job posts a
  range like "1–3 years" usually describes the role's level and pay band, and candidates above it often still
  apply. Treating the maximum as a hard ceiling would wrongly reject many of them.
- **Cost:** heavily over-qualified candidates are not filtered out; while labelling I sometimes felt they should
  score lower than the rule gives.
- **Fix I would make:** a soft penalty that grows with distance above the maximum (e.g. −5 per year above it),
  learned from recruiter feedback rather than hand-set.

### 2. Degree: the level is checked, the field of study is not
- **What happens:** JD 398 (NTT DATA, SAP ABAP) asks for "a Bachelor's degree in Computer Science, IT,
  Engineering or a related discipline". The parser reads this as "minimum level: bachelor's", so a B.Com or BBA
  resume passes the degree check. A human (and my gold label) says **fail**.
- **Why:** `jd.py::parse_degrees` extracts named degrees ("B.Tech/B.E.", "MCA") and the minimum level, but not
  the field words ("Computer Science", "IT", "related discipline").
- **Fix I would make:** extract the field words from the degree line and compare them with the resume's major
  (already parsed in education lines), with "related discipline" accepting nearby fields (IT ≈ CS ≈ ECE).

### 3. Required skills depend on the JD parser finding the right sections
- **What happens:** required skills come from the JD's Skills field and its requirement sections ("What you
  need", "Requirements", "Eligibility"). Skills named only in duties ("What you will do") are not required.
  A JD that puts real requirements in an unusually named section, or lists the team's whole stack in its Skills
  field, gives a skill list that is too short or too long.
- **Why:** section names vary a lot between employers; `skills.py::_REQUIREMENT_SECTION` is a keyword pattern.
- **Seen while labelling:** for some JDs I had to add skills the list missed, using the tool's "not in the list"
  boxes.
- **Fix I would make:** a small classifier for "requirement line vs duty line", trained on the labelled JD lines.

### 4. Skills outside the taxonomy are judged by exact wording only
- **What happens:** about 150 skills have aliases (ReactJS = React, k8s = Kubernetes). Tools outside that list
  (e.g. "ABAP", "IDoc", "BAPI" in the SAP JD) are only matched when the resume uses the JD's exact phrase; a different spelling
  is missed.
- **Why:** open-vocabulary matching (`skills.py::find_phrase`) is exact-phrase on purpose, so it can never
  claim a skill without verbatim evidence (zero hallucination by construction).
- **Fix I would make:** an embedding-based alias suggester whose proposals a human approves into the taxonomy.

### 5. Skill evidence is presence, not depth
- **What happens:** "used Python in one bullet" and "3 years of Python in production" both count as Python
  shown. Coverage measures breadth, not proficiency.
- **Why:** the rubric and the features count skills; the cross-encoder could in principle learn depth, but the
  training labels (from the rubric) never reward it.
- **Fix I would make:** weight evidence by where it appears (work experience > project > skills list) and by
  duration, and collect labels that reward depth.

### 6. Next to a keyword dump, real skills can be discarded too
- **What happens:** in the adversarial keyword-stuffing resumes, the "Keywords:" line sits right below the real
  grouped skills section. The parser treats the consecutive list lines as one block, flags it as a dump and
  drops it all, including a few real skills such as "English" or "Python".
- **Why:** `skills.py::_blocks` groups consecutive list-like lines; the dump rule then discards the whole block.
- **Cost:** errs on the safe side (never credits a dump) but under-counts real skills, so missing-skill
  precision drops on those resumes.
- **Fix I would make:** score lines individually inside a flagged block and keep lines that look like a normal
  grouped skills line ("Databases: MySQL, Redis").

### 7. The training labels are programmatic, so the model mostly learns the rubric
- **What happens:** the 1,328 training and validation labels come from the labelling-guide rules applied to the
  generator's ground truth. On those, skill coverage explains almost everything, and the fusion layer leans on
  it (coverage weight ≈ ±5.4 against ≈ ±0.2 for the cross-encoder).
- **Why:** labelling 1,300 pairs by hand was not feasible in four days; the brief allows programmatic labels.
- **How it is measured:** the hand-labelled gold set is the honest test of whether the rules match human
  judgement; the results table also shows "ours without the cross-encoder" (ablation) and gold results split
  into resumes built for that JD versus all others.
- **Fix I would make:** a few hundred hand labels on the pairs where the rubric is least certain (coverage near
  the 35 % and 60 % cut-offs), then retrain.

### 8. The cross-encoder reads only the first 512 tokens
- **What happens:** the JD (compressed to its facts and requirements) and the resume share 512 tokens, so most
  of a one-page resume's later sections are cut off.
- **Why:** MiniLM's limit; chosen for speed on a free CPU (the demo must answer in < 10 s).
- **Fix I would make:** feed the cross-encoder a compact resume (skills section, titles and dates, top bullets)
  or score resume sections separately and pool.

### 9. Data domain: synthetic resumes are cleaner than real ones
- **What happens:** all 260 + 32 resumes are generated (the brief forbids real personal data). They are
  well-formatted text PDFs with consistent dates; real resumes have tables, icons, images, odd date formats and
  typos.
- **Known gaps:** scanned or image-only PDFs produce no text (no OCR); tables and multi-column layouts beyond two
  columns are untested; Hinglish is covered only for headings, the summary and project notes, not Devanagari script.
- **Bullets come out as `(cid:127)`:** the PDF reader cannot name the bullet glyph, so every bullet line starts
  with that code in the extracted text. The parser and the model work on that raw text (it is consistent across
  training and test); the demo strips it from the evidence it shows (`predict.py::clean_evidence`). Mapping it to
  "•" in the reader itself would change the training text, so it waits for the next retraining.
- **Fix I would make:** OCR fallback (e.g. Tesseract) when a PDF has no text layer, and a test set of a few
  dozen real, consented resumes.

### 10. Location knows a fixed list of cities and phrases
- **What happens:** cities are matched against a list of Indian cities and metro groups (Delhi NCR), and
  relocation against phrases such as "open to relocation". Unlisted towns or phrasings give `unclear`.
- **By design:** location is never `fail` unless the JD restricts to local candidates (none in this data),
  because most candidates will relocate for a first job.

### 11. One labeller
- **What happens:** all gold labels are mine; there is no second annotator to measure agreement.
- **Mitigation:** eligibility, verdict and score were set blind (the rubric's suggestion stays hidden until saved),
  two review passes over all 100 pairs against the JD text and the resumes, and the agreement statistics in
  `label_tool.py stats`. A blind re-label of some pairs (`label_tool.py relabel`) to measure my own consistency was
  planned but not done before the deadline.

---

## Part B: mistakes on the gold and adversarial sets

From the final evaluation (`uv run python -m rozgar.evaluate`; list with `uv run python tools/worst_cases.py`).
The model gets **95 of 100 gold verdicts** and **31 of 32 adversarial verdicts** right. Every wrong verdict is
below, most confident first.

| Pair | My label | Model | Model's confidence | Cause |
|---|---|---|---|---|
| `333__R0248` | tweak (50) | skip (1) | 0.98 | B2: BCA/MCA not read as "CS or equivalent" → degree fail |
| `333__R0229` | tweak (45) | skip (1) | 0.98 | B2: same, BCA |
| `560__R0238` | tweak (40) | skip (1) | 0.98 | B4: batch read from the JD's title (2027), not its eligibility line (2026) |
| `361__R0212` | tweak (55) | skip (5) | 0.91 | B3: resume shows PostgreSQL and MySQL; the model does not count that as SQL |
| `598__R0247` | tweak (42) | skip (24) | 0.53 | B7: borderline, 3 of 8 skills |
| `451__A0015` (adversarial, Hinglish) | apply (71) | tweak (67) | 0.66 | B7: borderline |

Eligibility checks (4 per pair, 400 on gold) disagree with my labels 17 times; 3 of those change the verdict.
On the adversarial set all 128 checks agree.

### B1. When an eligibility check is misread, the model is confidently wrong
- **Seen in:** the three 0.98-confidence mistakes above.
- **Why:** any failed check sends the pair to **skip** through a hard gate (guide rule 1), and the gate's
  confidence is its precision on the validation split (0.98). That number is right on average but says nothing
  about *this* check: a degree "fail" from a strict reading of "or equivalent" gets the same 0.98 as a clear
  "Graduation year should be 2026" mismatch.
- **Fix I would make:** give each check a reliability (exact batch match high, degree "or equivalent" or a
  batch taken from a title low) and turn a low-reliability fail into **unclear** with a lower confidence, so
  the candidate is told to check rather than to skip.

### B2. Degree equivalence: "or equivalent", "comparable record"
- **Seen in:** `333__R0248`, `333__R0229`. JD 333 accepts "B.Sc., B.E. or B.Tech. in Computer Science or
  equivalent, or a comparable record of building real software". The parser keeps only the named degrees, so
  BCA/MCA fails, although both candidates also have 2–8 years of software work.
- **Fix I would make:** treat "or equivalent" as accepting degrees of the same level in a related field (the
  field check of Part A §2), and treat "comparable record" as a pass when the experience check passes.

### B3. A specific skill does not imply the general one (MySQL ⇒ SQL)
- **Seen in:** `361__R0212` (and `398__R0256`, verdict still right). A recruiter credits SQL for a resume that
  lists PostgreSQL and MySQL; the taxonomy holds them as separate skills.
- **Fix I would make:** "implies" links in the taxonomy (MySQL, PostgreSQL → SQL; Django → Python;
  React Native → React), used only to credit the general skill, never the reverse.

### B4. Self-contradicting JDs
- **JD 560** (title "2027 Batch", eligibility "Graduation year should be 2026"): the parser takes 2027 from the
  title; I labelled 2026 and 2027 graduates **unclear**. 5 batch disagreements, 1 wrong verdict (`560__R0238`).
- **JD 461** (Job type "Internship", Experience field "1–3 years"): the parser applies the 1-year minimum, so
  freshers fail; I read it as an internship where freshers pass. 6 experience disagreements, no wrong verdict
  (those candidates also lack the skills).
- **Fix I would make:** detect the conflict (title vs eligibility, job type vs experience) and return **unclear**
  with the reason, instead of picking one side.

### B5. Experience that depends on the degree
- **Seen in:** JD 619, "Bachelor + 2 years; Master + 0 years; PhD + 0 years". The parser reads a single
  2-year minimum, so an M.Tech fresher fails (`619__R0256`; I labelled pass). The verdict is still right.
  The same pattern appears in 4 training pairs and changes none of their verdicts.
- **Fix I would make:** parse "degree + years" pairs and check experience against the candidate's highest degree.

### B6. Degree field not checked (Part A §2) in numbers
- **On gold:** 3 disagreements (`398__R0222`, `560__R0223`, `573__R0227`: a non-technical degree for a
  CS/IT/Engineering JD), no wrong verdict, because those candidates also lack the skills.
- **In the training labels:** 53 training pairs are affected and 13 of them would get a different verdict,
  about 1.2 % label noise (validation split: 0). The model is trained on that noise.

### B7. Borderline cases: the model knows it is unsure
- `598__R0247` (skip 0.53 vs tweak 0.47) and the Hinglish `451__A0015` (tweak 0.66, score 67 against my 71)
  sit next to the verdict cut-offs. The confidence shows it; these are disagreements of degree, not of kind.

### B8. Bugs the adversarial set found, fixed before the final numbers
1. **Keyword dumps leaked through for skills outside the skill list.** The main matcher ignored the
   `Keywords:` dump, but the exact-phrase pass for other tools (Entity Framework, Kibana, scikit-learn, Rust,
   eBPF) did not, so 5 skills on 3 stuffing resumes were credited (verdicts still skip).
2. **"Tamil Nadu" counted as the Tamil language** ("Class XII (Tamil Nadu State Board)"), against JD 461's
   South-Indian-language requirement, which turned `461__R0228` into a wrong tweak.

Both fixed in `skills.py` / `features.py`. Re-running the old and new code on all 1,460 pairs changed only
those 5 pairs and no training pair, so the fusion layer did not need refitting. Hallucinated skills went from
0.005 (gold) / 0.014 (adversarial) to 0 on both.

### B9. What the headline numbers do not show
- **The cross-encoder adds almost nothing.** Without it, the gold results are identical and the adversarial
  set loses one Hinglish pair. Its standardised weight in the fusion layer is about 0.2, against about 5.3 for
  required-skill coverage (Part A §7). The verdict is decided by skill coverage and the eligibility rules.
- **Missing-skill precision and recall (0.997 / 1.000) are partly built in.** My gold skill ticks were
  pre-filled from the generator's record, and that record comes from the same skill matcher the model uses. I
  corrected it where I disagreed (e.g. SQL shown through MySQL), so the number measures agreement with my
  corrected labels, but it is not an independent test of reading skills from unseen resume styles.
- **Adversarial macro-F1 (0.65) understates the result.** The 32 adversarial labels contain no "tweak", so
  the one wrong "tweak" prediction gives that class an F1 of 0 and pulls the average down. Accuracy (31/32) is
  the fair figure for that set.
- **The gold set is small:** 100 pairs over 10 JDs. The bootstrap intervals in the results table (e.g. verdict
  macro-F1 0.94, 95 % CI 0.87–0.99) show how much the figures could move on other JDs.

### B10. Tested on a real resume: what synthetic data did not show
On 9 Dec I ran the live demo on my own resume (a real one-page PDF) against a real AI/ML internship
JD copied from LinkedIn. The verdict was right (apply, 98) and most evidence lines were real project or job lines, but
the test showed gaps the synthetic resumes and the rozgarjobs.in JDs never exposed:

| What happened | Why | Fix I would make |
|---|---|---|
| Machine Learning's evidence was the headline under my name, "AI/ML Engineer Intern" | the first sentence-like line containing an alias ("ML") is taken; the parser does not know the top lines are a header | rank evidence: project and job bullets first, then the summary, then the skills section; never the header block |
| Git's evidence was a link label, "GitHub: Automated-Diabetic-Retinopathy-Detection-System" | "GitHub" is an alias of Git; web addresses are ignored, but a link's display text is not | skip "GitHub: …" / "Live Demo: …" link-label lines as evidence when another line shows the skill |
| The demo labelled most evidence "project, job or certificate", including a wrapped line of my skills list and the summary | the label in `app.py` looks at one line at a time (commas and short items), not at the section it sits in | label by section heading (Technical Skills vs Projects vs Experience vs Summary) |
| "Possible keyword stuffing: Data Visualization" | Plotly, Matplotlib and Seaborn all map to that one skill, so it looked "repeated many times" | count repetitions of the words actually written, not of the canonical skill |
| "TensorFlow" listed as missing | the JD says "PyTorch **or** TensorFlow"; the parser reads an "or" list as needing every item | treat "A or B" as one requirement met by either |
| "Video Editing" listed as missing | a LinkedIn JD has no Skills field, so skills are taken from all of its text, including the company description ("an AI video editing platform") | without a Skills field, read requirements only from the "what we are looking for" part |

None of these changed the verdict or credited a skill the resume does not show, but they make the explanation less
trustworthy. They are the first things to fix before real users, and they show why a real-resume test set is the
most important missing piece of the evaluation.
