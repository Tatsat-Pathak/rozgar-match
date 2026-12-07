"""Eligibility checks: experience, batch, degree, location -> pass / fail / unclear + reason.

Rule of thumb: say "fail" only when both sides are explicit and contradict.
If either side is silent, say "unclear" (or "pass" when the JD sets no requirement).
"""
from __future__ import annotations

from .jd import ParsedJD, degree_level
from .resume import ResumeFacts
from .taxonomy import CLUSTERS, DEGREES


def _yrs(m: float) -> str:
    return f"{m / 12:.1f} years" if m >= 12 else f"{int(round(m))} months"


def check_experience(jd: ParsedJD, r: ResumeFacts) -> tuple[str, str]:
    ft = max(r.ft_months, (r.stated_years or 0) * 12)
    total = ft + r.intern_months
    entry_level = jd.is_internship or (jd.exp_max_months is not None and jd.exp_max_months <= 24) \
        or jd.exp_text == "fresher"
    if entry_level and ft >= 36:
        return "fail", f"This role is for freshers/interns, but your resume shows about {_yrs(ft)} of full-time work."
    lo = jd.exp_min_months
    if lo is None or lo == 0:
        return "pass", "The job does not ask for prior experience."
    need = _yrs(lo)
    if lo >= 12:
        if ft >= lo:
            return "pass", f"Needs {need}; your resume shows about {_yrs(ft)} of full-time work."
        if ft + 0.5 * r.intern_months >= lo:
            return "unclear", f"Needs {need}; you have {_yrs(ft)} full-time plus {_yrs(r.intern_months)} of internships — depends on whether internships count."
        return "fail", f"Needs {need}; your resume shows {_yrs(ft)} full-time" + \
            (f" and {_yrs(r.intern_months)} of internships." if r.intern_months else ".")
    if total >= lo:
        return "pass", f"Asks for about {need}; you have {_yrs(total)} of internship/work experience."
    return "unclear", f"Asks for about {need} of experience; your resume shows {_yrs(total)} — projects may or may not count."


def check_batch(jd: ParsedJD, r: ResumeFacts) -> tuple[str, str]:
    if not jd.batches:
        return "pass", "The job does not restrict graduation year."
    want = "/".join(map(str, jd.batches))
    if r.grad_year is None:
        return "unclear", f"Job wants the {want} batch, but your resume does not show a graduation year."
    if r.grad_year in jd.batches:
        return "pass", f"Job wants the {want} batch and you graduate in {r.grad_year}."
    return "fail", f"Job wants the {want} batch, but you graduate in {r.grad_year}."


def check_degree(jd: ParsedJD, r: ResumeFacts) -> tuple[str, str]:
    if not jd.degrees and not jd.degree_min_level:
        return "pass", "The job does not ask for a specific degree."
    if not r.degrees:
        return "unclear", "The job asks for a degree, but your resume does not clearly show one."
    best = max(r.degrees, key=degree_level)
    
    from .taxonomy import LEVEL_RANK
    if jd.degree_min_level and degree_level(best) >= LEVEL_RANK[jd.degree_min_level]:
        # "Bachelor's in CS, B.Tech in CS..." -> any degree at that level is accepted
        return "pass", f"Job needs a {jd.degree_min_level}'s degree; you have {best}."
    
    if jd.degrees:
        if set(r.degrees) & set(jd.degrees):
            return "pass", f"Job accepts {', '.join(jd.degrees)}; you have {', '.join(set(r.degrees) & set(jd.degrees))}."
        # a master's in the same track usually implies the matching bachelor's (e.g. M.Tech -> B.Tech)
        implied = {"M.Tech/M.E.": "B.Tech/B.E.", "MCA": "BCA", "M.Sc": "B.Sc", "M.Com": "B.Com"}
        if any(implied.get(d) in jd.degrees for d in r.degrees):
            return "pass", f"Job accepts {', '.join(jd.degrees)}; your {best} is a higher degree in the same track."
        return "fail", f"Job asks for {', '.join(jd.degrees)}; your resume shows {', '.join(r.degrees)}."
    need = jd.degree_min_level
    from .taxonomy import LEVEL_RANK
    if degree_level(best) >= LEVEL_RANK[need]:
        return "pass", f"Job needs a {need}'s degree; you have {best}."
    return "fail", f"Job needs a {need}'s degree; your highest is {best}."


def _same_area(a: str, b: str) -> bool:
    return a == b or any(a in c and b in c for c in CLUSTERS)


def check_location(jd: ParsedJD, r: ResumeFacts) -> tuple[str, str]:
    if jd.remote:
        return "pass", "The job is remote."
    if not jd.cities:
        return "pass", "The job does not state a location."
    where = ", ".join(jd.cities)
    if r.city and any(_same_area(r.city, c) for c in jd.cities):
        return "pass", f"The job is in {where} and you are in {r.city}."
    if r.relocate:
        return "pass", f"The job is in {where}; your resume says you can relocate."
    if not r.city:
        return "unclear", f"The job is in {where}; your resume does not say where you are."
    return "unclear", f"The job is in {where} and you are in {r.city} — apply only if you can relocate."


def check_all(jd: ParsedJD, r: ResumeFacts) -> dict[str, dict]:
    out = {}
    for name, fn in (("experience", check_experience), ("batch", check_batch),
                     ("degree", check_degree), ("location", check_location)):
        st, why = fn(jd, r)
        out[name] = {"status": st, "reason": why}
    return out
