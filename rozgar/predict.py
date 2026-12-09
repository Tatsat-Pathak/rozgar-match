"""Rozgar Match inference + fusion training.

Pipeline for one (resume, JD):
  PDF -> clean lines (hidden text removed) -> skill evidence + eligibility (features.py)
  -> cross-encoder logit (fine-tuned, train_ce.py)
  -> fusion: multinomial logistic regression over the features, temperature-scaled
  -> verdict = argmax; score = 100 * (P(apply) + 0.5 * P(tweak)).

Fusion is fit on the VAL split (the cross-encoder never trained on it), and the
temperature on out-of-fold logits from that same split.

Train fusion:  uv run python -m rozgar.predict fit
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES, analyse
from .jd import ParsedJD, jd_compact, parse_jd_record, parse_jd_text
from .resume import REF_DATE, pdf_to_lines, text_to_lines

CLASSES = ["apply", "tweak resume first", "skip"]
MODEL_DIR = Path("models")


class CrossEncoder:
    def __init__(self, path: str | Path, device: str = "cpu", threads: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        self.device = device

    def logits(self, jds: list[str], resumes: list[str], bs: int = 16) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(jds), bs):
                enc = self.tok(jds[i:i + bs], resumes[i:i + bs], truncation="longest_first", max_length=512,
                               padding=True, return_tensors="pt").to(self.device)
                out.append(self.model(**enc).logits.squeeze(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def _vec(feats: dict) -> np.ndarray:
    return np.array([feats[n] for n in FEATURE_NAMES], dtype=float)


def _sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))  # CE logit -> predicted score/100


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Fusion:
    def __init__(self, params: dict):
        self.p = params
        self.mu, self.sd = np.array(params["mean"]), np.array(params["std"])
        self.W, self.b = np.array(params["coef"]), np.array(params["intercept"])
        self.T = params["temperature"]
        self.classes = params["classes"]

    def proba(self, X: np.ndarray) -> np.ndarray:
        Z = np.clip((X - self.mu) / self.sd, -5, 5) @ self.W.T + self.b
        return _softmax(Z / self.T)

    @classmethod
    def load(cls, path=MODEL_DIR / "fusion.json"):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


_CID = re.compile(r"\(cid:\d+\)\s*")   # a PDF glyph the reader cannot name, usually a bullet "•"


def clean_evidence(line: str) -> str:
    """Evidence as shown to the user: without "(cid:127)" bullet codes. Still a piece of the resume text."""
    return _CID.sub("", line).strip()


def why_sentence(verdict: str, a, score: int) -> str:
    fails = [v["reason"] for v in a.eligible.values() if v["status"] == "fail"]
    req_missing = [m["skill"] for m in a.missing if m["priority"] == "required"]
    n_req = sum(1 for p in a.jd_skills.values() if p == "required")
    n_hit = n_req - len(req_missing)
    if fails and verdict == "skip":
        return "Skip this one: " + fails[0][0].lower() + fails[0][1:]
    if fails:
        return "Check eligibility before applying: " + fails[0][0].lower() + fails[0][1:]
    if verdict == "apply":
        return f"Good fit: your resume shows {n_hit} of the {n_req} skills this job asks for and you meet the basic eligibility, so go ahead and apply."
    if verdict == "tweak resume first":
        gap = ", ".join(req_missing[:3]) if req_missing else "the job's key skills"
        return f"Close, but first make your resume clearly show {gap} (only if you really have them), then apply."
    if req_missing:
        return f"Not a good match yet: this job needs {', '.join(req_missing[:3])}, which your resume does not show."
    return "Not a good match: your resume does not line up well with what this job asks for."


class Matcher:
    def __init__(self, model_dir: str | Path = MODEL_DIR, device: str = "cpu", threads: int | None = None):
        model_dir = Path(model_dir)
        self.ce = CrossEncoder(model_dir / "rozgar-ce", device, threads)
        self.fusion = Fusion.load(model_dir / "fusion.json")

    def predict(self, resume, jd: str | ParsedJD, ref: date | None = None, debug: bool = False,
                ablate_ce: bool = False) -> dict:
        """resume: path to a PDF, PDF bytes/file object, or plain text."""
        ref = ref or date.today()
        hidden, hidden_txt = 0, ""
        if isinstance(resume, str) and not resume.lower().endswith(".pdf"):
            lines = text_to_lines(resume)
        else:
            pt = pdf_to_lines(resume)
            lines, hidden, hidden_txt = pt.lines, pt.hidden_chars, pt.hidden_sample
        pj = parse_jd_text(jd) if isinstance(jd, str) else jd
        a = analyse(lines, pj, hidden, ref, hidden_text=hidden_txt)
        ce = float(self.ce.logits([jd_compact(pj)], ["\n".join(lines)])[0])
        feats = {"ce": _sigmoid(ce), **a.feats}
        if ablate_ce:  # ablation: replace the cross-encoder signal by its training mean
            feats["ce"] = float(self.fusion.mu[FEATURE_NAMES.index("ce")])
        if a.feats["n_fail"] > 0:
            # hard gate (LABELLING_GUIDE rule 1): an explicit eligibility contradiction means skip.
            # Its confidence is the gate's measured precision on the val split, not 100%.
            g = self.fusion.p.get("gate_p_skip", 0.95)
            probs = {"apply": (1 - g) / 2, "tweak resume first": (1 - g) / 2, "skip": g}
        else:
            p = self.fusion.proba(_vec(feats)[None])[0]
            probs = dict(zip(self.fusion.classes, p.tolist()))
        verdict = max(probs, key=probs.get)
        score = int(round(100 * (probs["apply"] + 0.5 * probs["tweak resume first"])))
        out = {
            "score": score,
            "verdict": verdict,
            "matched": [{**m, "evidence": clean_evidence(m["evidence"])} for m in a.matched],
            "missing": [m["skill"] for m in a.missing],
            "missing_detail": a.missing,
            "eligible": a.eligible,
            "why": why_sentence(verdict, a, score),
            "confidence": {k: round(v, 3) for k, v in probs.items()},
            "warnings": a.warnings,
        }
        if debug:
            out["features"] = feats
        return out


# ---------------------------------------------------------------- fusion fitting

def build_features(pairs: list[dict], jds: dict, res_text: dict, ce_logits, ref=REF_DATE) -> np.ndarray:
    X = []
    for p, c in zip(pairs, ce_logits):
        a = analyse(text_to_lines(res_text[p["resume_id"]]), jds[str(p["jd_id"])], 0, ref)
        X.append(_vec({"ce": _sigmoid(float(c)), **a.feats}))
    return np.array(X)


def fit(model_dir: Path = MODEL_DIR):
    """Fusion weights on TRAIN (with out-of-fold CE scores); temperature on VAL (final CE)."""
    from scipy.optimize import minimize_scalar
    from sklearn.linear_model import LogisticRegression

    from .io_utils import read_jsonl
    DATA = Path("data")
    jds = {str(j["id"]): parse_jd_record(j) for j in read_jsonl(DATA / "jds.jsonl")}
    res = {r["id"]: r["pdf_text"] for r in read_jsonl(DATA / "resumes" / "resumes_parsed.jsonl")}
    train = read_jsonl(DATA / "pairs_train.jsonl")
    val = read_jsonl(DATA / "pairs_val.jsonl")
    oof = json.loads((model_dir / "ce_oof_train.json").read_text(encoding="utf-8"))
    train = [p for p in train if p["pair_id"] in oof]
    Xtr = build_features(train, jds, res, [oof[p["pair_id"]] for p in train])
    fail_col = FEATURE_NAMES.index("n_fail")
    # the fusion model only ever sees pairs that pass the hard eligibility gate
    keep = Xtr[:, fail_col] == 0
    train = [p for p, k in zip(train, keep) if k]
    Xtr = Xtr[keep]
    ytr = np.array([CLASSES.index(p["verdict"]) for p in train])
    ce = CrossEncoder(model_dir / "rozgar-ce", "cuda" if _cuda() else "cpu")
    vl = ce.logits([jd_compact(jds[str(p["jd_id"])]) for p in val], [res[p["resume_id"]] for p in val])
    Xva_all = build_features(val, jds, res, vl)
    yva_all = np.array([CLASSES.index(p["verdict"]) for p in val])
    gated = Xva_all[:, fail_col] > 0
    # gate precision on val (Laplace-smoothed, capped at 0.99)
    gate_p = float(min(0.99, ((yva_all[gated] == 2).sum() + 1) / (gated.sum() + 2)))
    Xva, yva = Xva_all[~gated], yva_all[~gated]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-3, 1.0, np.maximum(sd, 0.05))  # constant/near-constant features must not blow up
    z = lambda X: np.clip((X - mu) / sd, -5, 5)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(z(Xtr), ytr)
    Zva = lr.decision_function(z(Xva))

    def nll(T):
        P = _softmax(Zva / T)
        return float(-np.mean(np.log(P[np.arange(len(yva)), yva] + 1e-12)))
    T = float(minimize_scalar(nll, bounds=(0.2, 10), method="bounded").x)
    acc_val = float(np.mean(Zva.argmax(1) == yva))
    params = {"features": FEATURE_NAMES, "classes": CLASSES, "mean": mu.tolist(), "std": sd.tolist(),
              "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(), "temperature": T,
              "weights_fit_on": f"train split, {len(ytr)} pairs, out-of-fold CE scores",
              "temperature_fit_on": f"val split, {len(yva)} pairs",
              "train_class_counts": np.bincount(ytr, minlength=3).tolist(),
              "val_class_counts": np.bincount(yva, minlength=3).tolist(),
              "val_nll_T1": nll(1.0), "val_nll_T": nll(T), "val_verdict_acc_ungated": acc_val,
              "gate_p_skip": gate_p, "gate_n_val": int(gated.sum())}
    (model_dir / "fusion.json").write_text(json.dumps(params, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in params.items() if k not in ("mean", "std", "coef", "intercept", "features")}, indent=1))
    for c, w in zip(CLASSES, lr.coef_):
        print(c.ljust(20), " ".join(f"{n}={v:+.2f}" for n, v in zip(FEATURE_NAMES, w)))


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        fit()
    else:
        print("usage: python -m rozgar.predict fit")
