"""Rozgar Match demo (Hugging Face Space / local).

Upload a resume PDF, paste a job description, get a readable verdict and the full JSON.
Runs on CPU: PDF parsing + rules + one 33M-parameter cross-encoder forward pass.
"""
from __future__ import annotations

import os
import re
import time
from datetime import date

import gradio as gr

from rozgar.predict import Matcher
from rozgar.resume import pdf_to_lines

MATCHER = Matcher(os.environ.get("ROZGAR_MODEL_DIR", "models"), device="cpu",
                  threads=int(os.environ.get("ROZGAR_THREADS", "2")))

VERDICT_HEAD = {"apply": "✅ Apply", "tweak resume first": "✏️ Tweak your resume first", "skip": "⛔ Skip"}
STATUS_ICON = {"pass": "✅", "fail": "❌", "unclear": "❔"}
FIELD_NAME = {"experience": "Experience", "batch": "Batch", "degree": "Degree", "location": "Location"}


def _md(text: str) -> str:
    """Resume or JD text shown inside Markdown: no accidental bold, links or table breaks."""
    return re.sub(r"([\\`*_{}\[\]<>#|~])", r"\\\1", text)


def evidence_kind(line: str) -> str:
    """Where the evidence sits: a skills-style list ("Languages: SQL, Go, Python") or a sentence about using the skill
    (a project, a job, a certificate). A job title line like "Java Developer Intern | Company | dates" is not a list."""
    items = [p.strip() for p in line.split(",")]
    prefixed = re.match(r"^[\w &/+.-]{2,30}:\s", line) and len(items) >= 3
    short_items = len(items) >= 3 and all(len(p.split()) <= 3 for p in items if p)
    return "skills list" if prefixed or short_items else "project, job or certificate"


def _short(text: str, n: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def summary_md(out: dict) -> str:
    """The JSON result as a page a fresher or a recruiter can read."""
    lines = [f"## {VERDICT_HEAD.get(out['verdict'], out['verdict'])} · score {out['score']} / 100", "", out["why"], ""]

    hidden = out.get("hidden_text")
    if hidden:
        lines += ["### 👻 Hidden text found in this PDF",
                  "This text is in the file but **invisible to a human reader** (white text on a white page, or a "
                  "microscopic font). It is shown here only so you can see it; **none of it was counted** as a skill.",
                  "", "```text", _short(hidden, 1200), "```", ""]
    for w in out.get("warnings", []):
        lines.append(f"> ⚠️ {_md(w)}")
    if out.get("warnings"):
        lines.append("")

    matched = out.get("matched", [])
    lines.append(f"### Skills your resume shows ({len(matched)})")
    if matched:
        lines += [f"- **{_md(m['skill'])}** — “{_md(_short(m['evidence']))}” · *{evidence_kind(m['evidence'])}*"
                  for m in matched]
    else:
        lines.append("- none of this job's skills")
    lines.append("")

    missing = out.get("missing", [])
    lines.append(f"### Skills the job asks for that your resume does not show ({len(missing)})")
    lines.append(", ".join(_md(s) for s in missing) if missing else "None: every skill the job lists is on your resume.")
    lines.append("")

    lines.append("### Eligibility")
    for field, v in out.get("eligible", {}).items():
        lines.append(f"- {STATUS_ICON.get(v['status'], '')} **{FIELD_NAME.get(field, field)}:** {_md(v['reason'])}")
    lines.append("")

    conf = out.get("confidence", {})
    if conf:
        lines.append("Model confidence: " + " · ".join(f"{k} {round(100 * p)} %" for k, p in conf.items()))
    return "\n".join(lines)


def run(pdf, resume_text, jd_text):
    if not jd_text or not jd_text.strip():
        raise gr.Error("Paste a job description.")
    if "\n" not in jd_text and "\\n" in jd_text:   # text copied from a JSON file: "\n" written out literally
        jd_text = jd_text.replace("\\n", "\n")
    if pdf is None and not (resume_text or "").strip():
        raise gr.Error("Upload a resume PDF (or paste resume text).")
    t0 = time.perf_counter()
    src = pdf if pdf is not None else resume_text
    out = MATCHER.predict(src, jd_text, ref=date.today())
    out.pop("missing_detail", None)
    if pdf is not None:
        pt = pdf_to_lines(pdf)
        if pt.hidden_chars > 20:   # same threshold as the warning in features.py
            out["hidden_text"] = pt.hidden_sample
    secs = time.perf_counter() - t0
    return summary_md(out), out, f"⏱️ {secs:.2f} s on CPU"


with gr.Blocks(title="Rozgar Match") as demo:
    gr.Markdown("# Rozgar Match\nShould this fresher apply? Upload a resume PDF and paste a job description. "
                "Every *matched* skill comes with the exact resume line as evidence.")
    with gr.Row():
        with gr.Column():
            pdf = gr.File(label="Resume PDF", file_types=[".pdf"], type="filepath")
            resume_text = gr.Textbox(label="…or paste resume text", lines=6)
            jd = gr.Textbox(label="Job description", lines=14)
            btn = gr.Button("Check match", variant="primary")
        with gr.Column():
            summary = gr.Markdown()
            lat = gr.Markdown()
            with gr.Accordion("Full JSON output", open=False):
                out = gr.JSON(label="Result")
    btn.click(run, [pdf, resume_text, jd], [summary, out, lat], api_name="match")
    gr.Markdown("Model card, data card and evaluation: see the GitHub repo linked in this Space's README.")

if __name__ == "__main__":
    demo.launch()
