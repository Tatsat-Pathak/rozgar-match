"""Parse a job description (scraped record or pasted text) into requirements."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .taxonomy import CITIES, DEGREES, LEVEL_RANK

FACT_LABELS = ["company", "role", "location", "work mode", "job type", "experience",
               "salary / stipend", "salary", "stipend", "skills", "posted on", "status",
               "batch", "eligibility", "qualification", "education", "degree"]
KNOWN_HEADINGS = ["quick facts", "job description", "about the role", "about us", "about the company",
                  "what you will do", "responsibilities", "key responsibilities", "what you need",
                  "requirements", "required skills", "skills required", "qualifications", "good to have",
                  "nice to have", "preferred", "eligibility", "who can apply", "pay and perks", "perks",
                  "benefits", "questions about this job", "about the job", "skills"]


@dataclass
class ParsedJD:
    title: str = ""
    text: str = ""
    facts: dict[str, str] = field(default_factory=dict)
    facts_skills: list[str] = field(default_factory=list)
    sections: dict[str, list[str]] = field(default_factory=dict)
    cities: list[str] = field(default_factory=list)
    remote: bool = False
    is_internship: bool = False
    exp_min_months: float | None = None
    exp_max_months: float | None = None
    exp_text: str = ""
    batches: list[int] = field(default_factory=list)
    batch_text: str = ""
    degrees: list[str] = field(default_factory=list)       # canonical names required (any of)
    degree_min_level: str | None = None                     # e.g. "bachelor" for "any graduate"
    degree_text: str = ""


def _is_heading(line: str) -> bool:
    l = line.strip().rstrip(":").lower()
    return l in KNOWN_HEADINGS or (line.strip().endswith(":") and len(l) < 40 and len(l.split()) <= 5)


def split_sections(lines: list[str]) -> dict[str, list[str]]:
    secs: dict[str, list[str]] = {"_top": []}
    cur = "_top"
    for line in lines:
        if not line.strip():
            continue
        if _is_heading(line):
            cur = line.strip().rstrip(":").lower()
            secs.setdefault(cur, [])
        else:
            secs[cur].append(line.strip())
    return {k: v for k, v in secs.items() if v}


def _facts_from_lines(lines: list[str]) -> dict[str, str]:
    facts = {}
    for i, line in enumerate(lines):
        l = line.strip()
        m = re.match(r"^([A-Za-z /]+?)\s*[:\-–]\s+(.+)$", l)
        if m and m.group(1).strip().lower() in FACT_LABELS:
            facts.setdefault(m.group(1).strip().lower(), m.group(2).strip())
        elif l.lower() in FACT_LABELS and i + 1 < len(lines):
            facts.setdefault(l.lower(), lines[i + 1].strip())
    return facts


_NUM = r"(\d+(?:\.\d+)?)"
_YR = r"(?:years?|yrs?)"
_MO = r"(?:months?|mos?)"


def parse_experience(text: str) -> tuple[float | None, float | None, str]:
    """Return (min_months, max_months, matched_text). None = not stated."""
    t = text.lower().replace("1/2", "0.5")          # "1/2-2 years" = half a year to 2 years
    pats = [
        (rf"{_NUM}\s*(?:-|–|to)\s*{_NUM}\s*{_YR}", lambda a, b: (float(a) * 12, float(b) * 12)),
        (rf"{_NUM}\s*\+\s*{_YR}", lambda a: (float(a) * 12, None)),
        (rf"(?:minimum|min\.?|at least|atleast)\s*(?:of\s*)?{_NUM}\s*{_YR}", lambda a: (float(a) * 12, None)),
        (rf"{_NUM}\s*{_YR}\s*(?:of\s*)?(?:experience|exp)", lambda a: (float(a) * 12, None)),
        (rf"{_NUM}\s*(?:-|–|to)\s*{_NUM}\s*{_MO}", lambda a, b: (float(a), float(b))),
        (rf"{_NUM}\s*\+?\s*{_MO}\s*(?:of\s*)?(?:experience|exp)", lambda a: (float(a), None)),
    ]
    for p, f in pats:
        m = re.search(p, t)
        if m:
            lo, hi = f(*m.groups())
            return lo, hi, m.group(0)
    # a bare value such as the Quick-facts field "2 years" / "6 months" = minimum required
    m = re.fullmatch(rf"\s*{_NUM}\s*({_YR}|{_MO})\s*", t)
    if m and len(t) < 20:
        n = float(m.group(1))
        return (n * 12 if m.group(2).startswith(("y", "Y")) else n), None, m.group(0).strip()
    if re.search(r"\bfreshers?\b|\bno experience\b|\b0\s*years?\b|entry[- ]level", t):
        return 0.0, 12.0, "fresher"
    return None, None, ""


def parse_batches(text: str) -> tuple[list[int], str]:
    t = text.lower()
    m = re.search(r"((?:20\d\d\s*(?:,|/|&|and|or|-|–)?\s*)+)\s*(?:batch|pass[- ]?outs?|graduates|passing year)", t)
    if not m:
        m = re.search(r"(?:batch|pass[- ]?out|passing year|graduating in|graduation year)\s*(?:of|:|-)?\s*((?:20\d\d\s*(?:,|/|&|and|or|-|–)?\s*)+)", t)
    if not m:
        return [], ""
    years = sorted({int(y) for y in re.findall(r"20\d\d", m.group(1))})
    # "2024-2026 batch" means a range
    if re.search(r"20\d\d\s*(?:-|–)\s*20\d\d", m.group(1)) and len(years) == 2:
        years = list(range(years[0], years[1] + 1))
    return years, m.group(0).strip()


def degree_mentions(text: str) -> list[str]:
    t = " " + text.lower() + " "
    found = []
    for canon, (aliases, _) in DEGREES.items():
        for a in aliases:
            if re.search(r"(?<![a-z])" + re.escape(a), t):
                found.append(canon)
                break
    return found


_OPTIONAL = re.compile(r"\bplus\b|preferred|not required|not mandatory|good to have|nice to have|added advantage|bonus", re.I)


def parse_degree(lines: list[str]) -> tuple[list[str], str | None, str]:
    """Only lines that state a requirement (not 'MBA is a plus') count."""
    reqs, min_level, txt = [], None, ""
    for line in lines:
        if _OPTIONAL.search(line):
            continue
        l = line.lower()
        bachelor = re.search(r"any (graduate|degree|stream)|bachelor'?s|graduation (in any|required)|graduate in any|"
                             r"\bgraduate or post", l)
        master = re.search(r"master'?s degree|post[- ]?graduat", l)
        
        if bachelor:   # "Bachelor's or Master's" / "Graduate or Post Graduate" -> a bachelor's is enough
            min_level, txt = "bachelor", line

        elif master and min_level != "bachelor":
            min_level, txt = "master", line
        d = degree_mentions(line)
        if d and re.search(r"degree|graduat|qualification|pursuing|completed|required|eligib|b\.|m\.|bca|mca|mba|bba", l):
            reqs.extend(d)
            txt = txt or line
    return sorted(set(reqs)), min_level, txt


def find_cities(text: str) -> list[str]:
    t = text.lower()
    out = []
    for canon, aliases in CITIES.items():
        if any(re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", t) for a in aliases):
            out.append(canon)
    return out


def parse_jd_text(text: str, title: str = "", facts: dict | None = None,
                  sections: dict | None = None) -> ParsedJD:
    lines = [l for l in text.splitlines()]
    jd = ParsedJD(title=title, text=text)
    jd.facts = {k.lower(): v for k, v in (facts or _facts_from_lines(lines)).items()}
    jd.sections = sections or split_sections(lines)
    if not jd.title:
        jd.title = jd.facts.get("role", next((l.strip() for l in lines if l.strip()), ""))
    if "skills" in jd.facts:
        jd.facts_skills = [s.strip() for s in re.split(r"[,;|]", jd.facts["skills"].replace("…", "")) if s.strip()]

    loc_txt = jd.facts.get("location", "") + " " + jd.facts.get("work mode", "")
    jd.remote = bool(re.search(r"\bremote\b|work from home|\bwfh\b", loc_txt if loc_txt.strip() else text, re.I))
    jd.cities = find_cities(loc_txt) if loc_txt.strip() else find_cities(" ".join(lines[:15]))
    jd.is_internship = bool(re.search(r"intern", jd.facts.get("job type", "") + " " + jd.title, re.I))

    elig_lines = []
    for name, ls in jd.sections.items():
        if re.search(r"eligib|requirement|what you need|qualification|who can apply|_top|skills", name):
            elig_lines.extend(ls)
            
    # the JD's own Experience field (Rozgar's summary) wins; requirement lines, then the body, are fallbacks.
    # (Body text often mentions years in a "good to have" or duties line, e.g. "2 years of X is a plus".)
    lo, hi, et = parse_experience(jd.facts.get("experience", ""))
    if lo is None:
        lo, hi, et = parse_experience(" \n".join(l for l in elig_lines if not _OPTIONAL.search(l)))
    if lo is None:
        # whole JD minus the site's generic FAQ ("Rozgar lists only entry-level roles (about 0-2 years)")
        body = "\n".join(l for k, ls in jd.sections.items() if not k.startswith("questions") for l in ls)
        lo, hi, et = parse_experience(body)
    jd.exp_min_months, jd.exp_max_months, jd.exp_text = lo, hi, et
    body = "\n".join(l for k, ls in jd.sections.items() if not k.startswith("questions") for l in ls)
    jd.batches, jd.batch_text = parse_batches(jd.facts.get("batch", "") + "\n" + body)
    if not jd.batches:  # batch stated only in the title, e.g. "2027 Graduate - Systems Engineer"
        m = re.search(r"\b(20[2-3]\d)\s*(?:graduates?|batch|pass[- ]?outs?)\b", jd.title, re.I)
        if m:
            jd.batches, jd.batch_text = [int(m.group(1))], m.group(0)
    deg_lines = elig_lines + [jd.facts.get(k, "") for k in ("qualification", "education", "degree", "eligibility")]
    jd.degrees, jd.degree_min_level, jd.degree_text = parse_degree([l for l in deg_lines if l])
    return jd


def parse_jd_record(rec: dict) -> ParsedJD:
    """rec: one line of data/jds.jsonl written by scrape.py."""
    secs = {k.lower(): v for k, v in rec.get("sections", {}).items()} or None
    return parse_jd_text(rec["text"], rec.get("title", ""), rec.get("facts") or None, secs)


def jd_compact(jd: ParsedJD, max_chars: int = 1400) -> str:
    """Short JD text for the cross-encoder: title, facts, requirement sections first."""
    parts = [jd.title]
    for k in ("job type", "experience", "location", "work mode", "skills"):
        if k in jd.facts:
            parts.append(f"{k}: {jd.facts[k]}")
    pri = [k for k in jd.sections if re.search(r"need|require|qualif|skill|eligib|good to have|nice", k)]
    rest = [k for k in jd.sections if k not in pri and not re.search(r"question|perk|pay|about us|about the company|quick facts", k)]
    for k in pri + rest:
        parts.append(f"{k}: " + " ".join(jd.sections[k]))
    return "\n".join(parts)[:max_chars]


def degree_level(canon: str) -> int:
    return LEVEL_RANK[DEGREES[canon][1]]
