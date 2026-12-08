"""Run every system on the gold and adversarial sets and write the results table.

Usage:
  uv run python -m rozgar.evaluate              # ours + TF-IDF + embedding; LLM from cached predictions
  uv run python -m rozgar.evaluate --run-llm    # also (re)run the zero-shot LLM (GPU recommended)
Outputs: results/preds/*.jsonl, results/results.json, results/results.md, README table.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .baselines import EmbedBaseline, LLMBaseline, ScoreToVerdict, TfidfBaseline
from .io_utils import read_jsonl, write_jsonl
from .jd import jd_compact, parse_jd_record
from .metrics import all_metrics, bootstrap
from .resume import REF_DATE

DATA, RES = Path("data"), Path("results")
PRED = RES / "preds"
METRIC_COLS = [("ndcg@5", "NDCG@5"), ("verdict_macro_f1", "Verdict macro-F1"), ("missing_precision", "Missing P"),
               ("missing_recall", "Missing R"), ("eligibility_acc", "Elig. acc"), ("ece_apply", "ECE ↓"),
               ("hallucination_rate", "Halluc. ↓")]


def load():
    jds = {str(j["id"]): j for j in read_jsonl(DATA / "jds.jsonl")}
    res = {r["id"]: r for r in read_jsonl(DATA / "resumes" / "resumes.jsonl")}
    for r in read_jsonl(DATA / "resumes" / "resumes_parsed.jsonl"):
        res[r["id"]]["pdf_text"] = r["pdf_text"]
    has_adv = (DATA / "adversarial.jsonl").exists()
    if has_adv:
        jds |= {str(j["id"]): j for j in read_jsonl(DATA / "adversarial" / "jds.jsonl")}
        res |= {r["id"]: r for r in read_jsonl(DATA / "adversarial" / "resumes.jsonl")}
    provisional = []
    if (DATA / "gold.jsonl").exists():
        gold = read_jsonl(DATA / "gold.jsonl")
    else:
        provisional.append("gold")
        gold = [{**g, **g["suggested"]} for g in read_jsonl(DATA / "gold_candidates.jsonl")]
    if (DATA / "adversarial_reviewed.jsonl").exists():
        adv = read_jsonl(DATA / "adversarial_reviewed.jsonl")
    elif has_adv:
        provisional.append("adversarial")
        adv = read_jsonl(DATA / "adversarial.jsonl")
    else:
        adv = []
    for rows in (gold, adv):
        for g in rows:
            g["eligible"] = {k: (v["status"] if isinstance(v, dict) else v) for k, v in g["eligible"].items()}
            g["eligible"] = {k: {"status": v} for k, v in g["eligible"].items()}
    val = read_jsonl(DATA / "pairs_val.jsonl")
    return jds, res, gold, adv, val, provisional


def run_ours(pairs, jds, res, threads=None, ablate_ce=False):
    from .predict import Matcher
    m = Matcher(threads=threads)
    out = []
    for p in pairs:
        r = res[p["resume_id"]]
        pr = m.predict(r["pdf"], parse_jd_record(jds[str(p["jd_id"])]), ref=REF_DATE, ablate_ce=ablate_ce)
        pr["p_apply"] = pr["confidence"]["apply"]
        out.append({"pair_id": p["pair_id"], **pr})
    return out, m


def run_scorer(model, pairs, val, jds, res):
    jt = lambda p: jd_compact(parse_jd_record(jds[str(p["jd_id"])]))
    vs = model.scores([jt(p) for p in val], [res[p["resume_id"]]["pdf_text"] for p in val])
    s2v = ScoreToVerdict().fit(vs, [p["verdict"] for p in val])
    s = model.scores([jt(p) for p in pairs], [res[p["resume_id"]]["pdf_text"] for p in pairs])
    v, pa = s2v.verdict(s), s2v.p_apply(s)
    return [{"pair_id": p["pair_id"], "score": float(x), "verdict": vv, "p_apply": float(a),
             "matched": None, "missing": None, "eligible": None} for p, x, vv, a in zip(pairs, s, v, pa)]


def run_llm(llm, pairs, jds, res):
    out = []
    for i, p in enumerate(pairs):
        jd_text = jd_compact(parse_jd_record(jds[str(p["jd_id"])]))
        o = llm.run(jd_text, res[p["resume_id"]]["pdf_text"], REF_DATE.isoformat())
        o["p_apply"] = None
        out.append({"pair_id": p["pair_id"], **o})
        if i % 20 == 0:
            print(f"  llm {i}/{len(pairs)}")
    return out


def calibrate_llm(llm_val, val, preds):
    """Isotonic P(apply) from the LLM's own score, fit on val (same treatment as the other baselines)."""
    from sklearn.isotonic import IsotonicRegression
    vm = {p["pair_id"]: p for p in val}
    s = np.array([x["score"] for x in llm_val])
    y = [1.0 if vm[x["pair_id"]]["verdict"] == "apply" else 0.0 for x in llm_val]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
    for x in preds:
        x["p_apply"] = float(iso.predict([x["score"]])[0])


def _fmt(v, ci=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    s = f"{v:.3f}"
    return s + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-llm", action="store_true")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    PRED.mkdir(parents=True, exist_ok=True)
    jds, res, gold, adv, val, provisional = load()
    sets = {"gold": gold, "adversarial": adv} if adv else {"gold": gold}
    systems: dict[str, dict] = defaultdict(dict)

    print("== ours")
    for name, pairs in sets.items():
        systems["Rozgar Match (ours)"][name], matcher = run_ours(pairs, jds, res)
        systems["Ablation: ours without cross-encoder"][name], _ = run_ours(pairs, jds, res, ablate_ce=True)
    print("== tf-idf")
    tr_ids = set(json.loads((DATA / "splits_jd.json").read_text(encoding="utf-8"))["train"])
    corpus = [jd_compact(parse_jd_record(j)) for k, j in jds.items() if k.isdigit() and int(k) in tr_ids]
    corpus += [r["pdf_text"] for p in read_jsonl(DATA / "pairs_train.jsonl") for r in [res[p["resume_id"]]]]
    tf = TfidfBaseline(corpus)
    for name, pairs in sets.items():
        systems[tf.name][name] = run_scorer(tf, pairs, val, jds, res)
    if not a.no_embed:
        print("== embedding")
        try:
            em = EmbedBaseline()
            for name, pairs in sets.items():
                systems[em.name][name] = run_scorer(em, pairs, val, jds, res)
        except Exception as e:  # noqa: BLE001
            print("embedding baseline failed:", e)
    llm_name = f"Zero-shot LLM ({a.llm_model.split('/')[-1]})"
    if a.run_llm:
        print("== llm (this is slow)")
        llm = LLMBaseline(a.llm_model)
        llm_val = run_llm(llm, val, jds, res)
        write_jsonl(PRED / "llm_val.jsonl", llm_val)
        for name, pairs in sets.items():
            preds = run_llm(llm, pairs, jds, res)
            write_jsonl(PRED / f"llm_{name}.jsonl", preds)
    if (PRED / "llm_gold.jsonl").exists():
        llm_val = read_jsonl(PRED / "llm_val.jsonl")
        for name in sets:
            preds = read_jsonl(PRED / f"llm_{name}.jsonl")
            calibrate_llm(llm_val, val, preds)
            systems[llm_name][name] = preds

    # ---- metrics
    results = {"provisional_labels": provisional, "ref_date": REF_DATE.isoformat(), "systems": {}}
    for sname, per in systems.items():
        results["systems"][sname] = {}
        for setname, preds in per.items():
            safe = sname.split(" (")[0].split(":")[0].lower().replace(" ", "_").replace("-", "")
            write_jsonl(PRED / f"{safe}_{setname}.jsonl", preds) if not safe.startswith("zeroshot_llm") else None
            pm = {p["pair_id"]: p for p in preds}
            rows = [{"jd_id": str(g["jd_id"]), "gold": g, "pred": pm[g["pair_id"]],
                     "resume_text": res[g["resume_id"]]["pdf_text"], "category": g.get("category")}
                    for g in sets[setname] if g["pair_id"] in pm]
            m = all_metrics(rows)
            if setname == "gold":
                m["ci95"] = bootstrap(rows, n=a.boot)
                # sanity check: is the system only good on resumes that were built around this JD?
                built = lambda r: res[r["gold"]["resume_id"]].get("meta", {}).get("target_jd") == r["gold"]["jd_id"]
                m["by_resume_kind"] = {}
                for kind, sub in (("built for this JD", [r for r in rows if built(r)]),
                                  ("all other resumes", [r for r in rows if not built(r)])):
                    if sub:
                        mm = all_metrics(sub)
                        m["by_resume_kind"][kind] = {k: mm[k] for k in ("n_pairs", "verdict_acc", "verdict_macro_f1",
                                                                        "missing_precision", "missing_recall",
                                                                        "eligibility_acc") if k in mm}
            else:
                cat = defaultdict(list)
                for r in rows:
                    cat[r["category"]].append(r["pred"]["verdict"] == r["gold"]["verdict"])
                m["per_category_verdict_acc"] = {k: float(np.mean(v)) for k, v in sorted(cat.items())}
            if any(p.get("parse_error") for p in preds):
                m["llm_parse_errors"] = sum(bool(p.get("parse_error")) for p in preds)
            results["systems"][sname][setname] = m

    # ---- latency of the full pipeline (PDF -> JSON) on CPU with 2 threads, like a free CPU Space
    try:
        from .predict import Matcher
        mm = Matcher(threads=2)
        times = []
        for g in gold[:25]:
            t0 = time.perf_counter()
            mm.predict(res[g["resume_id"]]["pdf"], jds[str(g["jd_id"])]["text"], ref=REF_DATE)
            times.append(time.perf_counter() - t0)
        results["latency_cpu_2threads_s"] = {"p50": statistics.median(times), "p95": float(np.percentile(times, 95)),
                                             "max": max(times), "n": len(times)}
    except Exception as e:  # noqa: BLE001
        results["latency_cpu_2threads_s"] = str(e)

    # ---- label quality
    lq = {}
    if (DATA / "gold_relabel.jsonl").exists() and (DATA / "gold.jsonl").exists():
        g1 = {g["pair_id"]: g for g in gold}
        rl = [r for r in read_jsonl(DATA / "gold_relabel.jsonl") if r["pair_id"] in g1]
        if rl:
            from scipy.stats import spearmanr
            lq["intra_annotator"] = {"n": len(rl),
                                     "verdict_kappa": kappa([g1[r["pair_id"]]["verdict"] for r in rl], [r["verdict"] for r in rl]),
                                     "verdict_agreement": float(np.mean([g1[r["pair_id"]]["verdict"] == r["verdict"] for r in rl])),
                                     "score_spearman": float(spearmanr([g1[r["pair_id"]]["score"] for r in rl], [r["score"] for r in rl]).statistic)}
    if (DATA / "train_audit.jsonl").exists():
        tr = {p["pair_id"]: p for p in read_jsonl(DATA / "pairs_train.jsonl")}
        au = [r for r in read_jsonl(DATA / "train_audit.jsonl") if r["pair_id"] in tr]
        if au:
            lq["train_label_audit"] = {"n": len(au),
                                       "verdict_agreement_with_rubric": float(np.mean([tr[r["pair_id"]]["verdict"] == r["verdict"] for r in au])),
                                       "verdict_kappa": kappa([tr[r["pair_id"]]["verdict"] for r in au], [r["verdict"] for r in au])}
    results["label_quality"] = lq
    results["set_sizes"] = {"gold_pairs": len(gold), "gold_jds": len({g["jd_id"] for g in gold}),
                            "adversarial_pairs": len(adv), "gold_verdicts": dict(Counter(g["verdict"] for g in gold))}
    (RES / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    md = render_md(results)
    (RES / "results.md").write_text(md, encoding="utf-8")
    readme = Path("README.md")
    if readme.exists():
        t = readme.read_text(encoding="utf-8")
        s, e = "<!-- RESULTS START -->", "<!-- RESULTS END -->"
        if s in t and e in t:
            t = t[:t.index(s) + len(s)] + "\n" + md + "\n" + t[t.index(e):]
            readme.write_text(t, encoding="utf-8")
    print(md)


def render_md(r: dict) -> str:
    out = []
    if r["provisional_labels"]:
        out.append(f"> ⚠️ PROVISIONAL: {', '.join(r['provisional_labels'])} labels are not hand-reviewed yet. "
                   "Do not report these numbers.\n")
    sz = r["set_sizes"]
    out.append(f"**Gold set** ({sz['gold_pairs']} hand-labelled pairs, {sz['gold_jds']} JDs; 95% CI from a JD-level bootstrap)\n")
    out.append("| System | " + " | ".join(c for _, c in METRIC_COLS) + " |")
    out.append("|---" * (len(METRIC_COLS) + 1) + "|")
    for s, per in r["systems"].items():
        g = per.get("gold")
        if not g:
            continue
        out.append(f"| {s} | " + " | ".join(_fmt(g.get(k), g["ci95"].get(k)) for k, _ in METRIC_COLS) + " |")
    kinds = [(s, per["gold"].get("by_resume_kind", {})) for s, per in r["systems"].items() if per.get("gold")]
    if any(k for _, k in kinds):
        out.append("\n**Gold, split by resume kind** (resumes built around this JD vs all others; verdict accuracy / macro-F1)\n")
        out.append("| System | built for this JD | all other resumes |")
        out.append("|---|---|---|")
        for s, k in kinds:
            cell = lambda d: f"{d['verdict_acc']:.2f} / {d['verdict_macro_f1']:.2f} (n={d['n_pairs']})" if d else "n/a"
            out.append(f"| {s} | {cell(k.get('built for this JD'))} | {cell(k.get('all other resumes'))} |")
    if sz["adversarial_pairs"]:
        out.append(f"\n**Adversarial set** ({sz['adversarial_pairs']} pairs)\n")
        out.append("| System | " + " | ".join(c for _, c in METRIC_COLS) + " | Verdict acc |")
        out.append("|---" * (len(METRIC_COLS) + 2) + "|")
    for s, per in r["systems"].items():
        g = per.get("adversarial")
        if g:
            out.append(f"| {s} | " + " | ".join(_fmt(g.get(k)) for k, _ in METRIC_COLS) + f" | {_fmt(g['verdict_acc'])} |")
    cats = sorted({c for per in r["systems"].values() for c in per.get("adversarial", {}).get("per_category_verdict_acc", {})})
    if cats:
        out.append("\n**Adversarial verdict accuracy by category**\n")
        out.append("| System | " + " | ".join(cats) + " |")
        out.append("|---" * (len(cats) + 1) + "|")
        for s, per in r["systems"].items():
            pc = per.get("adversarial", {}).get("per_category_verdict_acc", {})
            out.append(f"| {s} | " + " | ".join(_fmt(pc.get(c)) for c in cats) + " |")
    lat = r.get("latency_cpu_2threads_s")
    if isinstance(lat, dict):
        out.append(f"\nEnd-to-end latency (PDF → JSON, CPU, 2 threads, n={lat['n']}): "
                   f"p50 {lat['p50']:.2f}s, p95 {lat['p95']:.2f}s, max {lat['max']:.2f}s.")
    lq = r.get("label_quality", {})
    if "intra_annotator" in lq:
        x = lq["intra_annotator"]
        out.append(f"\nIntra-annotator check (n={x['n']} gold pairs relabelled blind): verdict κ = {x['verdict_kappa']:.2f}, "
                   f"agreement {x['verdict_agreement']:.0%}, score Spearman {x['score_spearman']:.2f}.")
    if "train_label_audit" in lq:
        x = lq["train_label_audit"]
        out.append(f"\nTraining-label audit (n={x['n']} rubric-labelled train pairs, hand-checked): "
                   f"agreement {x['verdict_agreement_with_rubric']:.0%}, κ = {x['verdict_kappa']:.2f}.")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
