"""Hand-labelling tool (local Gradio app). Follow LABELLING_GUIDE.md.

  uv run python label_tool.py gold      # label the gold set            -> data/gold.jsonl
  uv run python label_tool.py relabel   # blind re-label 20 gold pairs   -> data/gold_relabel.jsonl  (consistency check)
  uv run python label_tool.py audit     # blind-label 40 TRAIN pairs     -> data/train_audit.jsonl   (rubric check)
  uv run python label_tool.py adv       # review adversarial pairs       -> data/adversarial_reviewed.jsonl
  uv run python label_tool.py stats     # how your labels compare with the rubric (prints, no app)

Blind labelling: in gold / audit mode only the JD skills the resume really contains are pre-ticked (generator ground
truth, which you check and correct); the four eligibility checks, the verdict and the score are yours, with a
"Suggest" button that turns YOUR ticks and checks into the guide's verdict and score. relabel mode is fully blind. Only AFTER you save does the tool
show what the rubric said for that pair (top of the next page), and both are stored for the agreement statistics.
(adv mode shows the expected labels, because there you are reviewing them.)

Freeze check: the first saved gold label records a fingerprint of the gold pairs (gold_candidates.jsonl plus the
text of every JD and resume in it) in data/gold_freeze.json. If the data changes later (someone reruns
gen_resumes / pairs), the tool refuses to start, so labels can never silently point at different resumes.

Progress is saved after every pair; close the app any time and start it again: it opens at the first unlabelled
pair. Previous / Next / Go to move through ALL pairs; a saved pair shows your label, and saving it again replaces
it. "Delete this pair's label" removes one label.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from rozgar.io_utils import read_jsonl
from rozgar.jd import parse_jd_record
from rozgar.resume import resume_facts
from rozgar.skills import extract_jd_skills, is_soft

DATA = Path("data")
MODE = sys.argv[1] if len(sys.argv) > 1 else "gold"
FIELDS = ["experience", "batch", "degree", "location"]
VERDICTS = ["apply", "tweak resume first", "skip"]
BANDS = {"apply": (70, 100), "tweak resume first": (40, 69), "skip": (0, 39)}
FREEZE = DATA / "gold_freeze.json"

if MODE not in ("gold", "relabel", "audit", "adv", "stats"):
    raise SystemExit(__doc__)

jds = {str(j["id"]): j for j in read_jsonl(DATA / "jds.jsonl")}
if (DATA / "adversarial" / "jds.jsonl").exists():
    jds |= {str(j["id"]): j for j in read_jsonl(DATA / "adversarial" / "jds.jsonl")}
res = {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "resumes" / "resumes_parsed.jsonl")}
if (DATA / "adversarial" / "resumes.jsonl").exists():
    res |= {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "adversarial" / "resumes.jsonl")}


# ---------------------------------------------------------------- freeze check
def fingerprint(cands: list[dict]) -> str:
    """sha256 over the gold pairs and the exact text of every JD and resume they use."""
    h = hashlib.sha256()
    for c in sorted(cands, key=lambda c: c["pair_id"]):
        h.update(json.dumps([c["pair_id"], c.get("suggested")], sort_keys=True).encode())
        h.update(jds[str(c["jd_id"])]["text"].encode())
        h.update(res[c["resume_id"]].encode())
    return h.hexdigest()


def check_freeze(cands: list[dict], labels_exist: bool) -> None:
    fp = fingerprint(cands)
    if FREEZE.exists():
        saved = json.loads(FREEZE.read_text(encoding="utf-8"))
        if saved["sha256"] != fp:
            raise SystemExit(
                "STOP: the gold pairs changed since labelling started (" + saved["created_at"] + ").\n"
                "Your saved labels in data/gold.jsonl would no longer match their resumes / JDs.\n"
                "Restore the data from the commit you labelled (git checkout <commit> -- data/), or, if you\n"
                "really want to start over, move data/gold.jsonl and data/gold_freeze.json away.")
    elif labels_exist:   # labels from before the freeze check existed: freeze what is there now
        write_freeze(fp, len(cands))


def write_freeze(fp: str, n: int) -> None:
    FREEZE.write_text(json.dumps({"sha256": fp, "pairs": n,
                                  "created_at": datetime.now().isoformat(timespec="seconds")}, indent=1),
                      encoding="utf-8")


# ---------------------------------------------------------------- what to label
gold_cands = read_jsonl(DATA / "gold_candidates.jsonl")
OUT = {"gold": "gold.jsonl", "relabel": "gold_relabel.jsonl", "audit": "train_audit.jsonl",
       "adv": "adversarial_reviewed.jsonl"}
if MODE in ("gold", "relabel", "stats"):
    check_freeze(gold_cands, (DATA / "gold.jsonl").exists())

if MODE == "stats":
    items, out_path = [], None
elif MODE == "gold":
    items = gold_cands
elif MODE == "relabel":
    if not (DATA / "gold.jsonl").exists():
        raise SystemExit("Label the gold set first.")
    sugg = {c["pair_id"]: c["suggested"] for c in gold_cands}
    items = read_jsonl(DATA / "gold.jsonl")
    random.Random(1).shuffle(items)
    # compare the re-label with your FIRST label, not with the rubric
    items = [{**{k: it[k] for k in ("pair_id", "jd_id", "resume_id")},
              "suggested": {k: it[k] for k in ("score", "verdict", "matched", "missing", "eligible")},
              "compare_with": "your first label"} for it in items[:20]]
elif MODE == "audit":
    items = read_jsonl(DATA / "pairs_train.jsonl")
    random.Random(2).shuffle(items)
    items = [{**it, "suggested": {k: it[k] for k in ("score", "verdict", "matched", "missing", "eligible")}}
             for it in items[:40]]
else:  # adv: the expected labels are shown pre-filled for review
    items = [{**it, "suggested": {k: it[k] for k in ("score", "verdict", "matched", "missing", "eligible")}}
             for it in read_jsonl(DATA / "adversarial.jsonl")]
out_path = DATA / OUT[MODE] if MODE != "stats" else None


def load_done() -> list[dict]:
    """Saved labels, one per pair (if a pair was saved twice, e.g. by an older version of this tool, the later
    label wins)."""
    rows = read_jsonl(out_path) if out_path and out_path.exists() else []
    last = {r["pair_id"]: r for r in rows}
    return [last[pid] for pid in dict.fromkeys(r["pair_id"] for r in rows)]


# ---------------------------------------------------------------- stats
def agreement(rows: list[dict]) -> str:
    rows = [r for r in rows if r.get("rubric")]
    if not rows:
        return "no labels yet"
    n = len(rows)
    v = sum(r["verdict"] == r["rubric"]["verdict"] for r in rows)
    sc = sum(abs(r["score"] - r["rubric"]["score"]) for r in rows) / n
    el = {f: sum(r["eligible"][f] == r["rubric"]["eligible"][f] for r in rows) for f in FIELDS}
    sk = [len(set(r["matched"]) ^ set(r["rubric"]["matched"])) for r in rows]
    conf: dict[tuple[str, str], int] = {}
    for r in rows:
        conf[(r["verdict"], r["rubric"]["verdict"])] = conf.get((r["verdict"], r["rubric"]["verdict"]), 0) + 1
    lines = [f"{n} labels | verdict agrees with the rubric: {v}/{n} = {v / n:.0%} | mean |score difference|: {sc:.1f}",
             "eligibility agreement: " + ", ".join(f"{f} {el[f] / n:.0%}" for f in FIELDS),
             f"pairs where your matched skills differ from the rubric's: {sum(x > 0 for x in sk)}/{n}",
             "verdict table (rows = you, columns = rubric):",
             "                        " + "".join(f"{c:>20s}" for c in VERDICTS)]
    for a in VERDICTS:
        lines.append(f"{a:>22s}  " + "".join(f"{conf.get((a, b), 0):>20d}" for b in VERDICTS))
    return "\n".join(lines)


if MODE == "stats":
    for name in ("gold.jsonl", "gold_relabel.jsonl", "train_audit.jsonl"):
        p = DATA / name
        if p.exists():
            print(f"\n== {name}  ({'vs your first label' if 'relabel' in name else 'vs the rubric'})")
            print(agreement(read_jsonl(p)))
    raise SystemExit(0)

import gradio as gr  # noqa: E402  (only needed for the app)

BLIND = MODE in ("gold", "relabel", "audit")
# gold / audit: the JD skills the resume really contains (generator ground truth, NOT a model or the rubric's
# verdict) are pre-ticked to save time; you check and correct them. Eligibility, verdict and score stay blind.
# relabel stays fully blind (it measures your own consistency).
PRETICK = MODE in ("gold", "audit")


# ---------------------------------------------------------------- one pair
def jd_reading(jd_rec: dict) -> tuple[str, list[str]]:
    """What the parser read from the JD (a reading aid for the four checks), and its skill list."""
    pj = parse_jd_record(jd_rec)
    sk = extract_jd_skills(pj)
    exp = "not stated"
    if pj.exp_min_months is not None:
        exp = f"{pj.exp_min_months / 12:g}" + (f"-{pj.exp_max_months / 12:g}" if pj.exp_max_months else "+") + " years"
    loc = "remote" if pj.remote else (", ".join(pj.cities) or "not stated")
    md = (f"**Parser's reading of the JD (check it against the text):** experience **{exp}**"
          f"{' (internship)' if pj.is_internship else ''} · batch **{', '.join(map(str, pj.batches)) or 'not stated'}**"
          f" · degree **{', '.join(pj.degrees) or pj.degree_min_level or 'not stated'}** · location **{loc}**")
    choices = [f"{s}  [{'required' if p == 'required' else 'good to have'}]" for s, p in
               sorted(sk.items(), key=lambda x: (x[1] != "required", x[0].lower()))]
    return md, choices


def resume_reading(text: str) -> str:
    f = resume_facts(text.splitlines())
    return (f"**Parser's reading of the resume (check it):** graduation **{f.grad_year or '?'}** · degrees "
            f"**{', '.join(f.degrees) or '?'}** · full-time **{f.ft_months:g} months** · internships "
            f"**{f.intern_months:g} months** · city **{f.city or '?'}**")


def skill_name(choice: str) -> str:
    return choice.rsplit("  [", 1)[0]


def saved_map() -> dict[str, dict]:
    return {r["pair_id"]: r for r in load_done()}


def page(i: int, last_msg: str = ""):
    """Pair number i (0-based) of ALL items; shows your saved label if there is one."""
    saved = saved_map()
    n = len(items)
    if i >= n:
        msg = (f"### End of the list: {len(saved)} of {n} pairs labelled.\n\n{last_msg}\n\nUse **First unlabelled** or "
               "**Go to** to revisit any pair. `uv run python label_tool.py stats` prints the agreement numbers.")
        return [msg, "", "", "", "", gr.update(choices=[], value=[]), "", "", None, None] + [None] * 4 + ["", ""]
    it = items[i]
    jd_rec, rtext = jds[str(it["jd_id"])], res[it["resume_id"]]
    jd_md, choices = jd_reading(jd_rec)
    rec = saved.get(it["pair_id"])
    status = "✅ saved (editing it re-saves over it)" if rec else "not labelled yet"
    head = f"### Pair {i + 1} of {n}  ·  `{it['pair_id']}`  ·  {status}  ·  labelled so far: {len(saved)}/{n}"
    if PRETICK and not rec:
        head += "  \n_Skills are pre-ticked from what the resume really contains: check them, untick or add where you disagree._"
    if it.get("category"):
        head += f"\n**Adversarial case:** {it['category']}: {it.get('note', '')}"
    if last_msg:
        head += "\n\n" + last_msg
    s = it.get("suggested") or {}
    names = {skill_name(c) for c in choices}
    if rec:   # your own saved label
        checked = [c for c in choices if skill_name(c) in set(rec["matched"])]
        em = ", ".join(x for x in rec["matched"] if x not in names)
        ex = ", ".join(x for x in rec["missing"] if x not in names)
        el = [rec["eligible"].get(f) for f in FIELDS]
        return [head, jd_rec["text"], rtext, jd_md, resume_reading(rtext), gr.update(choices=choices, value=checked),
                em, ex, rec["score"], rec["verdict"]] + el + [rec.get("why", ""), rec.get("notes", "")]
    if BLIND:
        checked, el, verdict, score = [], [None] * 4, None, None
        if PRETICK:
            checked = [c for c in choices if skill_name(c) in set(s.get("matched", []))]
    else:   # adv: review the expected labels
        checked = [c for c in choices if skill_name(c) in set(s.get("matched", []))]
        el = [s.get("eligible", {}).get(f) for f in FIELDS]
        verdict, score = s.get("verdict"), s.get("score")
    return [head, jd_rec["text"], rtext, jd_md, resume_reading(rtext),
            gr.update(choices=choices, value=checked), "", "", score, verdict] + el + ["", ""]


def compare_msg(rec: dict, ref: dict, who: str) -> str:
    parts = [f"**Last pair `{rec['pair_id']}`:** you → **{rec['verdict']} {rec['score']}**, "
             f"{who} → **{ref['verdict']} {ref['score']}**"]
    diff_el = [f"{f}: you {rec['eligible'][f]}, {who} {ref['eligible'][f]}" for f in FIELDS
               if rec["eligible"][f] != ref["eligible"].get(f)]
    if diff_el:
        parts.append("eligibility differs (" + "; ".join(diff_el) + ")")
    extra = sorted(set(rec["matched"]) - set(ref["matched"]))
    less = sorted(set(ref["matched"]) - set(rec["matched"]))
    if extra or less:
        parts.append("skills: " + ", ".join([f"you matched {extra}"] * bool(extra) + [f"{who} matched {less}"] * bool(less)))
    if rec["verdict"] == ref["verdict"] and not diff_el:
        parts.append("✓ same verdict")
    parts.append("_(Disagreeing is fine: your label is the truth. If the rubric is right and you missed something, "
                 "use Undo last.)_")
    return "  \n".join(parts)


def write_all(rows: list[dict]) -> None:
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def first_unlabelled() -> int:
    saved = saved_map()
    return next((k for k, it in enumerate(items) if it["pair_id"] not in saved), len(items))


def build_app():
    def save(i, score, verdict, checked, extra_m, extra_x, e1, e2, e3, e4, why, notes):
        if i >= len(items):
            return [i] + page(i)
        els = [e1, e2, e3, e4]
        if verdict is None or score is None or any(e is None for e in els):
            raise gr.Error("Set all four eligibility checks, the verdict and the score first.")
        score = int(score)
        lo, hi = BANDS[verdict]
        if not lo <= score <= hi:
            raise gr.Error(f"A '{verdict}' score must be {lo}-{hi} (guide section 4).")
        if "fail" in els and verdict != "skip":
            raise gr.Error("An eligibility check failed, so the verdict must be 'skip' (guide section 3).")
        if "fail" in els and score > 20:
            raise gr.Error("A failed eligibility check means a skip score of 0-20 (guide section 4).")
        it = items[i]
        all_sk = {skill_name(c) for c in jd_reading(jds[str(it["jd_id"])])[1]}
        mine = {skill_name(c) for c in checked}
        em = {x.strip() for x in extra_m.split(",") if x.strip()}
        ex = {x.strip() for x in extra_x.split(",") if x.strip()}
        rec = {"pair_id": it["pair_id"], "jd_id": it["jd_id"], "resume_id": it["resume_id"],
               "score": score, "verdict": verdict,
               "matched": sorted(mine | em), "missing": sorted((all_sk - mine) | ex),
               "eligible": dict(zip(FIELDS, els)), "why": why.strip(), "notes": notes.strip(),
               "labelled_at": datetime.now().isoformat(timespec="seconds"), "label_source": f"hand ({MODE})",
               "skills_prefilled": PRETICK}
        for k in ("category", "note", "jd_modified"):
            if k in it:
                rec[k] = it[k]
        ref = it.get("suggested")
        if ref and MODE != "adv":
            rec["rubric" if MODE != "relabel" else "first_label"] = ref
        if MODE == "gold" and not FREEZE.exists():
            write_freeze(fingerprint(gold_cands), len(gold_cands))
        rows = load_done()
        pos = next((k for k, r in enumerate(rows) if r["pair_id"] == rec["pair_id"]), None)
        if pos is None:
            rows.append(rec)
        else:
            rows[pos] = rec          # re-saving a pair replaces its old label
        write_all(rows)
        msg = compare_msg(rec, ref, "your first label" if MODE == "relabel" else "rubric") if (ref and BLIND) else ""
        return [i + 1] + page(i + 1, msg)

    def go(i):
        i = max(0, min(int(i), len(items)))
        return [i] + page(i)

    def goto(n):
        if n is None:
            raise gr.Error("Type a pair number first.")
        return go(int(n) - 1)

    def clear(i):
        if i >= len(items):
            raise gr.Error("No pair here.")
        rows = load_done()
        pid = items[i]["pair_id"]
        if not any(r["pair_id"] == pid for r in rows):
            raise gr.Error("This pair has no saved label.")
        write_all([r for r in rows if r["pair_id"] != pid])
        return [i] + page(i, f"Deleted your label for `{pid}`.")

    def suggest(i, checked, extra_m, extra_x, e1, e2, e3, e4):
        """Verdict and score from YOUR ticks and eligibility choices (LABELLING_GUIDE sections 3-4). Adjust freely."""
        if i >= len(items):
            raise gr.Error("Nothing to score.")
        els = dict(zip(FIELDS, [e1, e2, e3, e4]))
        if any(v is None for v in els.values()):
            raise gr.Error("Set the four eligibility checks first.")
        choices = jd_reading(jds[str(items[i]["jd_id"])])[1]
        req = [c for c in choices if c.endswith("[required]") and not is_soft(skill_name(c))]
        n_em = len([x for x in extra_m.split(",") if x.strip()])
        n_ex = len([x for x in extra_x.split(",") if x.strip()])
        shown = sum(c in checked for c in req) + n_em
        total = len(req) + n_em + n_ex
        c = shown / total if total else 0.5
        unclear = sum(v == "unclear" for v in els.values())
        if "fail" in els.values():
            verdict, score = "skip", 15 if c >= 0.35 else 8
        elif c >= 0.60 and els["experience"] != "unclear":
            verdict, score = "apply", max(70, round(70 + (c - 0.60) / 0.40 * 25) - 5 * unclear)
        elif c >= 0.35:
            verdict, score = "tweak resume first", max(40, min(69, round(40 + (c - 0.35) / 0.25 * 25) - 5 * unclear))
        else:
            verdict, score = "skip", max(5, min(39, round(100 * c)))
        gr.Info(f"{shown} of {total} required skills shown ({c:.0%}) -> {verdict} {score}. Adjust if you disagree.")
        return verdict, score

    with gr.Blocks(title=f"Rozgar Match labelling ({MODE})") as app:
        idx = gr.State(0)
        head = gr.Markdown()
        with gr.Row():
            prev_btn = gr.Button("◀ Previous")
            next_btn = gr.Button("Next ▶ (without saving)")
            first_btn = gr.Button("First unlabelled")
            goto_n = gr.Number(label="Go to pair number", precision=0, minimum=1, maximum=len(items))
            goto_btn = gr.Button("Go")
        with gr.Row():
            jd_box = gr.Textbox(label="Job description", lines=26, max_lines=40)
            res_box = gr.Textbox(label="Resume (text as extracted from the PDF)", lines=26, max_lines=40)
        jd_md = gr.Markdown()
        res_md = gr.Markdown()
        gr.Markdown("**1. Eligibility** (guide section 1)")
        with gr.Row():
            els = [gr.Radio(["pass", "fail", "unclear"], label=f) for f in FIELDS]
        gr.Markdown("**2. Skills**: tick every JD skill the resume shows (guide section 2). Unticked = missing.")
        matched = gr.CheckboxGroup(label="JD skills")
        with gr.Row():
            extra_m = gr.Textbox(label="JD skills not in the list that the resume SHOWS (comma-separated)")
            extra_x = gr.Textbox(label="JD skills not in the list that the resume LACKS (comma-separated)")
        gr.Markdown("**3. Verdict and 4. Score** (score must sit in the verdict's band: apply 70-100, tweak 40-69, skip 0-39)")
        with gr.Row():
            verdict = gr.Radio(VERDICTS, label="Verdict")
            score = gr.Number(label="Score (0-100)", precision=0, minimum=0, maximum=100)
        why = gr.Textbox(label="Why, in one sentence (optional; used as reference 'why' text)")
        notes = gr.Textbox(label="Notes (edge cases, judgement calls)")
        with gr.Row():
            sug_btn = gr.Button("Suggest verdict & score (from your ticks and checks)")
            btn = gr.Button("Save & next", variant="primary")
            clear_btn = gr.Button("Delete this pair's label")
        outs = [head, jd_box, res_box, jd_md, res_md, matched, extra_m, extra_x, score, verdict] + els + [why, notes]
        app.load(lambda: go(first_unlabelled()), None, [idx] + outs)   # open at the first unlabelled pair
        btn.click(save, [idx, score, verdict, matched, extra_m, extra_x] + els + [why, notes], [idx] + outs)
        prev_btn.click(lambda i: go(i - 1), [idx], [idx] + outs)
        next_btn.click(lambda i: go(i + 1), [idx], [idx] + outs)
        first_btn.click(lambda: go(first_unlabelled()), None, [idx] + outs)
        goto_btn.click(goto, [goto_n], [idx] + outs)
        clear_btn.click(clear, [idx], [idx] + outs)
        sug_btn.click(suggest, [idx, matched, extra_m, extra_x] + els, [verdict, score])
    return app


if __name__ == "__main__":
    build_app().launch()
