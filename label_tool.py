"""Hand-labelling tool (local Gradio app).

  uv run python label_tool.py gold      # label the gold set -> data/gold.jsonl
  uv run python label_tool.py adv       # review adversarial expected labels -> data/adversarial_reviewed.jsonl
  uv run python label_tool.py relabel   # blind re-label 20 gold pairs (intra-annotator check) -> data/gold_relabel.jsonl
  uv run python label_tool.py audit     # hand-check 40 rubric-labelled TRAIN pairs -> data/train_audit.jsonl

Follow LABELLING_GUIDE.md. In "gold" mode the score and verdict start EMPTY (decide them first);
skill and eligibility boxes are pre-filled from the resume generator's ground truth (never from
the model being evaluated) and must be checked and corrected by you.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr

from rozgar.io_utils import read_jsonl

DATA = Path("data")
MODE = sys.argv[1] if len(sys.argv) > 1 else "gold"
FIELDS = ["experience", "batch", "degree", "location"]
VERDICTS = ["apply", "tweak resume first", "skip"]

jds = {str(j["id"]): j for j in read_jsonl(DATA / "jds.jsonl")}
if (DATA / "adversarial" / "jds.jsonl").exists():
    jds |= {str(j["id"]): j for j in read_jsonl(DATA / "adversarial" / "jds.jsonl")}
res = {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "resumes" / "resumes_parsed.jsonl")}
if (DATA / "adversarial" / "resumes.jsonl").exists():
    res |= {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "adversarial" / "resumes.jsonl")}

if MODE == "gold":
    items, out_path = read_jsonl(DATA / "gold_candidates.jsonl"), DATA / "gold.jsonl"
elif MODE == "adv":
    items, out_path = read_jsonl(DATA / "adversarial.jsonl"), DATA / "adversarial_reviewed.jsonl"
elif MODE == "relabel":
    items = read_jsonl(DATA / "gold.jsonl")
    random.Random(1).shuffle(items)
    items, out_path = items[:20], DATA / "gold_relabel.jsonl"
elif MODE == "audit":
    items = read_jsonl(DATA / "pairs_train.jsonl")
    random.Random(2).shuffle(items)
    items, out_path = items[:40], DATA / "train_audit.jsonl"
else:
    raise SystemExit(__doc__)

done = {r["pair_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
todo = [it for it in items if it["pair_id"] not in done]
FULL = MODE in ("gold", "adv")


def suggestion(it):
    if MODE == "gold":
        return it["suggested"]
    if MODE == "adv":
        return it
    return None


def show(i):
    if i >= len(todo):
        return ["### All done 🎉", "", "", None, None, gr.update(choices=[], value=[]), "", ""] + ["pass"] * 4 + [""]
    it = todo[i]
    s = suggestion(it)
    jd = jds[str(it["jd_id"])]
    head = f"### {i + 1} / {len(todo)}  (done before: {len(done)})  — `{it['pair_id']}`"
    if it.get("category"):
        head += f"\n**Adversarial category:** {it['category']} — {it.get('note', '')}  \n**JD modified:** {it.get('jd_modified') or 'no'}"
    skills = sorted(set((s or {}).get("matched", [])) | set((s or {}).get("missing", [])))
    score = s["score"] if (s and MODE == "adv") else None
    verdict = s["verdict"] if (s and MODE == "adv") else None
    el = (s or {}).get("eligible", {})
    el = [el.get(f, "pass") if isinstance(el.get(f, "pass"), str) else el[f]["status"] for f in FIELDS]
    return [head, jd["text"], res[it["resume_id"]], score, verdict,
            gr.update(choices=skills, value=(s or {}).get("matched", [])), "", ""] + el + [""]


def save(i, score, verdict, matched, extra_m, extra_x, e1, e2, e3, e4, notes):
    if i >= len(todo):
        return [i] + show(i)
    if score is None or verdict is None:
        raise gr.Error("Set a score and a verdict first.")
    it = todo[i]
    rec = {"pair_id": it["pair_id"], "jd_id": it["jd_id"], "resume_id": it["resume_id"],
           "score": int(score), "verdict": verdict, "notes": notes,
           "labelled_at": datetime.now().isoformat(timespec="seconds"), "label_source": f"hand ({MODE})"}
    if FULL:
        s = suggestion(it)
        jd_sk = set(s.get("matched", [])) | set(s.get("missing", []))
        em = [x.strip() for x in extra_m.split(",") if x.strip()]
        ex = [x.strip() for x in extra_x.split(",") if x.strip()]
        rec["matched"] = sorted(set(matched) | set(em))
        rec["missing"] = sorted((jd_sk - set(matched)) | set(ex))
        rec["eligible"] = dict(zip(FIELDS, [e1, e2, e3, e4]))
        for k in ("category", "note", "jd_modified"):
            if k in it:
                rec[k] = it[k]
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return [i + 1] + show(i + 1)


with gr.Blocks(title=f"Rozgar Match labelling — {MODE}") as demo:
    idx = gr.State(0)
    head = gr.Markdown()
    with gr.Row():
        jd_box = gr.Textbox(label="Job description", lines=28, max_lines=40)
        res_box = gr.Textbox(label="Resume (text as extracted from the PDF)", lines=28, max_lines=40)
    with gr.Row():
        score = gr.Slider(0, 100, step=1, label="Score (0-100) — see guide bands", value=None)
        verdict = gr.Radio(VERDICTS, label="Verdict")
    matched = gr.CheckboxGroup(label="JD skills the resume SHOWS (unchecked = missing)", visible=FULL)
    with gr.Row(visible=FULL):
        extra_m = gr.Textbox(label="Extra matched JD skills (comma-separated)")
        extra_x = gr.Textbox(label="Extra missing JD skills (comma-separated)")
    with gr.Row(visible=FULL):
        els = [gr.Radio(["pass", "fail", "unclear"], label=f) for f in FIELDS]
    notes = gr.Textbox(label="Notes (why, edge cases)")
    btn = gr.Button("Save & next", variant="primary")
    outs = [head, jd_box, res_box, score, verdict, matched, extra_m, extra_x] + els + [notes]
    demo.load(lambda: show(0), None, outs)
    btn.click(save, [idx, score, verdict, matched, extra_m, extra_x] + els + [notes], [idx] + outs)

if __name__ == "__main__":
    demo.launch()
