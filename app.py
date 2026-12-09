"""Rozgar Match demo (Hugging Face Space / local).

Upload a resume PDF, paste a job description, get the JSON back.
Runs on CPU: PDF parsing + rules + one 33M-parameter cross-encoder forward pass.
"""
from __future__ import annotations

import os
import time
from datetime import date

import gradio as gr

from rozgar.predict import Matcher

MATCHER = Matcher(os.environ.get("ROZGAR_MODEL_DIR", "models"), device="cpu",
                  threads=int(os.environ.get("ROZGAR_THREADS", "2")))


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
    return out, f"⏱️ {time.perf_counter() - t0:.2f} s on CPU"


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
            out = gr.JSON(label="Result")
            lat = gr.Markdown()
    btn.click(run, [pdf, resume_text, jd], [out, lat], api_name="match")
    gr.Markdown("Model card, data card and evaluation: see the GitHub repo linked in this Space's README.")

if __name__ == "__main__":
    demo.launch()
