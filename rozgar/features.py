"""Everything the fusion model sees about one (resume, JD) pair, except the cross-encoder score."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

from .eligibility import check_all
from .jd import ParsedJD, parse_jd_text
from .resume import REF_DATE, resume_facts
from .skills import (SkillHit, extract_jd_skills, extract_resume_skills, find_in_line, find_phrase, is_list_line,
                     is_soft)
from .taxonomy import SKILLS

# Stuffing / hidden text are NOT fusion features: no training resume contains them (we do not train on
# attack examples), so a learned weight would be meaningless. They are handled by design instead:
# hidden text is dropped when reading the PDF, and skills that appear only on a stuffed line are not
# counted as matched (skills.py).
FEATURE_NAMES = ["ce", "cov_req", "cov_req_ctx", "cov_all", "log_n_req", "n_fail", "n_unclear",
                 "exp_fail", "batch_fail", "degree_fail", "exp_unclear"]


def hidden_jd_skills(hidden_text: str, jd_sk: dict) -> list[str]:
    """The JD's skills written in the resume's hidden text: a deliberate attempt to fool keyword matching."""
    if not hidden_text:
        return []
    found = {c for c, _ in find_in_line(hidden_text)}
    found |= {s for s in jd_sk if s not in SKILLS and find_phrase([hidden_text], s)}
    return sorted((s for s in jd_sk if s in found), key=lambda s: (jd_sk[s] != "required", s))


@dataclass
class PairAnalysis:
    jd: ParsedJD
    jd_skills: dict
    matched: list = field(default_factory=list)   # [{"skill", "evidence"}]
    missing: list = field(default_factory=list)   # [{"skill", "priority"}]
    eligible: dict = field(default_factory=dict)
    feats: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def analyse(resume_lines: list[str], jd: ParsedJD | str, hidden_chars: int = 0,
            ref: date = REF_DATE, hidden_text: str = "") -> PairAnalysis:
    if isinstance(jd, str):
        jd = parse_jd_text(jd)
    jd_sk = extract_jd_skills(jd)
    rs = extract_resume_skills(resume_lines)
    facts = resume_facts(resume_lines, ref)
    a = PairAnalysis(jd=jd, jd_skills=jd_sk)
    req = [s for s, p in jd_sk.items() if p == "required" and not is_soft(s)] or \
          [s for s, p in jd_sk.items() if p == "required"]
    # skills outside the skill list (from the JD's Skills field) are matched by exact phrase,
    # never on a keyword-dump line (same rule as the skill list: a dump is not evidence)
    dump = set(rs.stuffed_lines)
    phrase_lines = [l for l in resume_lines if l.strip() not in dump]
    for s in jd_sk:
        if s not in SKILLS and s not in rs.hits and (ev := find_phrase(phrase_lines, s)):
            rs.hits[s] = SkillHit(s, ev, not is_list_line(ev))
    for s in sorted(jd_sk, key=lambda x: (jd_sk[x] != "required", x)):
        if s in rs.hits:
            a.matched.append({"skill": s, "evidence": rs.hits[s].evidence})
        else:
            a.missing.append({"skill": s, "priority": jd_sk[s]})
    a.eligible = check_all(jd, facts)
    st = {k: v["status"] for k, v in a.eligible.items()}
    hit_req = [s for s in req if s in rs.hits]
    ctx_req = [s for s in hit_req if rs.hits[s].in_context]
    a.feats = {
        "cov_req": len(hit_req) / len(req) if req else 0.5,
        "cov_req_ctx": len(ctx_req) / len(req) if req else 0.5,
        "cov_all": sum(1 for s in jd_sk if s in rs.hits) / len(jd_sk) if jd_sk else 0.5,
        "log_n_req": math.log1p(len(req)),
        "n_fail": sum(v == "fail" for v in st.values()),
        "n_unclear": sum(v == "unclear" for v in st.values()),
        "exp_fail": float(st["experience"] == "fail"),
        "batch_fail": float(st["batch"] == "fail"),
        "degree_fail": float(st["degree"] == "fail"),
        "exp_unclear": float(st["experience"] == "unclear"),
        "stuffing": float(rs.stuffing),
        "hidden_text": float(hidden_chars > 20),
    }
    if rs.stuffing:
        a.warnings.append("Possible keyword stuffing: " + "; ".join(rs.stuffing_reasons))
    if hidden_chars > 20:
        msg = f"Ignored {hidden_chars} characters of hidden (white or microscopic) text in the PDF"
        hid = hidden_jd_skills(hidden_text, jd_sk)
        if hid:
            shown = ", ".join(hid[:8]) + (f" and {len(hid) - 8} more" if len(hid) > 8 else "")
            msg += f": it names {len(hid)} of this JD's skills ({shown}), none of them credited"
        a.warnings.append(msg + ".")
    if not jd_sk:
        a.warnings.append("No known skills found in the JD; skill matching is unreliable for this job.")
    return a
