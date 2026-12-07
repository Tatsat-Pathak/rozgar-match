"""The three required baselines.

1. TF-IDF cosine (fit on training-side JD + resume text only).
2. Zero-shot embedding cosine: BAAI/bge-small-en-v1.5, no fine-tuning.
3. Zero-shot prompted LLM: Qwen/Qwen2.5-1.5B-Instruct run locally (no API), asked for the full JSON.

Score-only baselines (1, 2) get a verdict from two thresholds and P(apply) from an
isotonic map, both fit on the VAL split only -- the same data our fusion layer uses,
so the comparison is fair.
"""
from __future__ import annotations

import json
import re

import numpy as np

from .skills import canonicalize

VERDICTS = ["apply", "tweak resume first", "skip"]


class TfidfBaseline:
    name = "TF-IDF cosine"

    def __init__(self, corpus: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(corpus)

    def scores(self, jds: list[str], res: list[str]) -> np.ndarray:
        A, B = self.vec.transform(jds), self.vec.transform(res)
        return 100 * np.asarray(A.multiply(B).sum(1)).ravel()  # rows are L2-normalised -> cosine


class EmbedBaseline:
    name = "Zero-shot embedding (bge-small-en-v1.5)"

    def __init__(self, model="BAAI/bge-small-en-v1.5", device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device=device)

    def scores(self, jds: list[str], res: list[str]) -> np.ndarray:
        q = self.m.encode(["Represent this sentence for searching relevant passages: " + j for j in jds],
                          normalize_embeddings=True, batch_size=32)
        d = self.m.encode(res, normalize_embeddings=True, batch_size=32)
        return 100 * (q * d).sum(1)


class ScoreToVerdict:
    """Thresholds + isotonic P(apply), fit on val."""

    def fit(self, s: np.ndarray, gold_verdicts: list[str]):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.metrics import f1_score
        qs = np.quantile(s, np.linspace(0.02, 0.98, 49))
        best = (-1, None)
        for i, lo in enumerate(qs):
            for hi in qs[i:]:
                pred = [self._v(x, lo, hi) for x in s]
                f = f1_score(gold_verdicts, pred, labels=VERDICTS, average="macro", zero_division=0)
                if f > best[0]:
                    best = (f, (float(lo), float(hi)))
        self.lo, self.hi = best[1]
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            s, [1.0 if v == "apply" else 0.0 for v in gold_verdicts])
        return self

    @staticmethod
    def _v(x, lo, hi):
        return "apply" if x >= hi else ("tweak resume first" if x >= lo else "skip")

    def verdict(self, s: np.ndarray) -> list[str]:
        return [self._v(x, self.lo, self.hi) for x in s]

    def p_apply(self, s: np.ndarray) -> np.ndarray:
        return self.iso.predict(s)


PROMPT = """You help Indian freshers decide whether to apply to a job.
Read the JOB and the RESUME and answer with ONLY a JSON object, no other text:
{{"score": <0-100 integer, how well the resume fits the job>,
 "verdict": "apply" | "tweak resume first" | "skip",
 "matched": [{{"skill": "<skill the job asks for>", "evidence": "<exact line copied from the resume>"}}],
 "missing": ["<skill the job asks for that the resume does not show>"],
 "eligible": {{"experience": "pass|fail|unclear", "batch": "pass|fail|unclear", "degree": "pass|fail|unclear", "location": "pass|fail|unclear"}},
 "why": "<one plain sentence>"}}
Rules: "apply" = meets eligibility and shows most required skills; "tweak resume first" = eligible but some
required skills are not shown; "skip" = fails an eligibility rule or shows few required skills.
"fail" only if the job and the resume clearly contradict; "unclear" if either is silent. Today is {today}.

JOB:
{jd}

RESUME:
{resume}
"""


class LLMBaseline:
    name = "Zero-shot LLM (Qwen2.5-1.5B-Instruct)"

    def __init__(self, model="Qwen/Qwen2.5-1.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        dt = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            self.m = AutoModelForCausalLM.from_pretrained(model, dtype=dt)        # transformers >= 4.56
        except TypeError:
            self.m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dt)
        self.m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.name = f"Zero-shot LLM ({model.split('/')[-1]})"

    def run(self, jd: str, resume: str, today: str) -> dict:
        msgs = [{"role": "user", "content": PROMPT.format(jd=jd[:2500], resume=resume[:3500], today=today)}]
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = self.tok(prompt, return_tensors="pt").to(self.m.device)
        with self.torch.no_grad():
            out = self.m.generate(**enc, max_new_tokens=600, do_sample=False, pad_token_id=self.tok.eos_token_id)
        txt = self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_llm_json(txt)


def parse_llm_json(txt: str) -> dict:
    m = re.search(r"\{.*\}", txt, re.S)
    obj = None
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if not isinstance(obj, dict):
        return {"score": 0, "verdict": "skip", "matched": [], "missing": [],
                "eligible": {k: {"status": "unclear"} for k in ("experience", "batch", "degree", "location")},
                "parse_error": True,
                "raw": txt[:500]}
    v = str(obj.get("verdict", "skip")).lower().strip()
    v = "tweak resume first" if "tweak" in v else ("apply" if v.startswith("apply") else "skip")
    try:
        score = float(obj.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    matched = []
    for x in obj.get("matched", []) or []:
        if isinstance(x, dict):
            matched.append({"skill": canonicalize(str(x.get("skill", ""))) or str(x.get("skill", "")),
                            "evidence": str(x.get("evidence", ""))})
        else:
            matched.append({"skill": canonicalize(str(x)) or str(x), "evidence": ""})
    missing = [canonicalize(str(x)) or str(x) for x in (obj.get("missing", []) or [])]
    el = obj.get("eligible", {}) or {}
    elig = {k: {"status": str(el.get(k, "unclear")).lower() if str(el.get(k, "")).lower() in ("pass", "fail", "unclear") else "unclear"}
            for k in ("experience", "batch", "degree", "location")}
    return {"score": max(0, min(100, score)), "verdict": v, "matched": matched, "missing": missing,
            "eligible": elig, "parse_error": False}
