"""Resume reading: PDF -> clean lines (hidden text removed) -> structured facts."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .jd import degree_mentions, find_cities
from .taxonomy import DEGREES, LEVEL_RANK

REF_DATE = date(2026, 12, 1)  # fixed "today" for reproducible evaluation; the demo uses date.today()

# ------------------------------------------------------------------ PDF reading


def _is_hidden(ch: dict, page_w: float, page_h: float) -> bool:
    """White / near-white text, microscopic text, or text drawn off the page."""
    col = ch.get("non_stroking_color")
    if col is not None:
        vals = list(col) if isinstance(col, (list, tuple)) else [col]
        try:
            vals = [float(v) for v in vals]
        except (TypeError, ValueError):
            vals = []
        if len(vals) in (1, 3) and vals and min(vals) >= 0.93:      # gray / RGB white
            return True
        if len(vals) == 4 and max(vals) <= 0.07:                     # CMYK white
            return True
    if ch.get("size", 10) < 3.5:
        return True
    if ch["x0"] < 0 or ch["x1"] > page_w + 1 or ch["top"] < 0 or ch["bottom"] > page_h + 1:
        return True
    return False


def _column_split(page) -> float | None:
    """Find a vertical gutter (for two-column resumes). Returns x of the gutter or None."""
    words = page.extract_words()
    if len(words) < 30:
        return None
    w = page.width
    bins = [0] * 100
    for wd in words:
        for b in range(int(wd["x0"] / w * 100), min(99, int(wd["x1"] / w * 100)) + 1):
            bins[b] += 1
    
    # the gutter is the WIDEST run of (almost) empty bins in the middle of the page; taking the first sparse
    # bin instead can land inside the left column where its short lines end, and cut words in half
    limit = len(words) * 0.01
    runs, start = [], None
    for b in range(28, 73):
        if b < 72 and bins[b] <= limit:
            start = b if start is None else start
        elif start is not None:
            runs.append((b - start, start, b - 1))
            start = None
    for _, a, z in sorted(runs, reverse=True):
        # inside the run, put the cut where it crosses the fewest words and is farthest from any word edge
        xs = [a / 100 * w + k for k in range(int((z + 1 - a) / 100 * w) + 1)]
        def cost(x):
            cross = sum(1 for wd in words if wd["x0"] < x < wd["x1"])
            gap = min((abs(x - e) for wd in words for e in (wd["x0"], wd["x1"])), default=0)
            return cross, -gap
        x = min(xs, key=cost)
        left = sum(1 for wd in words if wd["x1"] <= x)
        right = sum(1 for wd in words if wd["x0"] >= x)
        crossing = sum(1 for wd in words if wd["x0"] < x < wd["x1"])
        if left > 0.15 * len(words) and right > 0.15 * len(words) and crossing <= limit:
            return x
    return None


@dataclass
class PdfText:
    lines: list[str]
    hidden_chars: int
    hidden_sample: str


def pdf_to_lines(path_or_file) -> PdfText:
    import pdfplumber

    lines: list[str] = []
    hidden, hidden_txt = 0, []
    with pdfplumber.open(path_or_file) as pdf:
        for page in pdf.pages:
            pw, ph = page.width, page.height
            for ch in page.chars:
                if _is_hidden(ch, pw, ph):
                    hidden += 1
                    if len(hidden_txt) < 3000:   # enough to name the skills hidden in it (features.py warning)
                        hidden_txt.append(ch["text"])
            clean = page.filter(lambda o: o.get("object_type") != "char" or not _is_hidden(o, pw, ph))
            gutter = _column_split(clean)
            regions = [clean] if gutter is None else [
                clean.crop((0, 0, gutter, ph)), clean.crop((gutter, 0, pw, ph))]
            for reg in regions:
                txt = reg.extract_text() or ""
                lines.extend(l.rstrip() for l in txt.splitlines())
    return PdfText([l for l in lines if l.strip()], hidden, "".join(hidden_txt).strip())


def text_to_lines(text: str) -> list[str]:
    return [l.rstrip() for l in text.splitlines() if l.strip()]

# ------------------------------------------------------------------ sections

HEADINGS = {
    "experience": r"(work\s+)?experience|employment|work history|professional experience|internships?|"
                  r"kaam ka anubhav|anubhav|work ex",
    "education": r"education|academics?|academic (details|background|qualifications?)|qualifications?|shiksha|padhai",
    "skills": r"(technical\s+)?skills|skill set|tech stack|technologies|tools|skills aur tools",
    "projects": r"projects?|academic projects|personal projects|mere projects",
    "summary": r"summary|profile|objective|about( me)?|career objective|mere baare mein|parichay",
    "certifications": r"certifications?|courses|achievements|awards|extra[- ]curricular|positions? of responsibility",
}


def heading_of(line: str) -> str | None:
    l = line.strip().rstrip(":").strip().lower()
    if len(l) > 40:
        return None
    for name, pat in HEADINGS.items():
        if re.fullmatch(pat, l):
            return name
    return None


def split_resume(lines: list[str]) -> dict[str, list[str]]:
    secs: dict[str, list[str]] = {"header": []}
    cur = "header"
    for line in lines:
        h = heading_of(line)
        if h:
            cur = h
            secs.setdefault(cur, [])
            continue
        secs.setdefault(cur, []).append(line.strip())
    return secs

# ------------------------------------------------------------------ dates

_MON = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_MON_RE = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_MON_NC = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_TOK = (rf"(?:{_MON_NC}\s*[,'’]?\s*(?:\d{{4}}|\d{{2}})"   # Jun 2023 / Jun'23 / June, 2023
        r"|\d{1,2}\s*[/\-.]\s*\d{4}"                       # 06/2023
        r"|\d{4})")                                        # 2023
_END = r"(?:present|current|now|till date|to date|ongoing|abhi tak|abhi)"
RANGE_RE = re.compile(rf"(?<![\d/])({_TOK})\s*(?:-|–|—|to|se)\s*({_TOK}|{_END})(?![\d/])", re.I)


def _parse_tok(tok: str, is_end: bool, ref: date) -> tuple[int, int] | None:
    t = tok.strip().lower()
    if re.fullmatch(_END, t):
        return ref.year, ref.month
    m = re.match(_MON_RE + r"\s*[,'’]?\s*(\d{4}|\d{2})", t)
    if m:
        y = int(m.group(2))
        y = y + 2000 if y < 100 else y
        return y, _MON[m.group(1)[:3]]
    m = re.match(r"(\d{1,2})\s*[/\-.]\s*(\d{4})", t)
    if m and 1 <= int(m.group(1)) <= 12:
        return int(m.group(2)), int(m.group(1))
    m = re.fullmatch(r"(\d{4})", t)
    if m:
        return int(m.group(1)), (12 if is_end else 1)
    return None


def ranges_in(line: str, ref: date) -> list[tuple[int, int]]:
    """Return list of (start_index, end_index) month indices (year*12+month) found in a line."""
    out = []
    for m in RANGE_RE.finditer(line):
        a, b = _parse_tok(m.group(1), False, ref), _parse_tok(m.group(2), True, ref)
        if a and b:
            s, e = a[0] * 12 + a[1], b[0] * 12 + b[1]
            if 1990 * 12 < s <= e <= ref.year * 12 + ref.month + 1:
                out.append((s, e))
    return out


def _months(intervals: list[tuple[int, int]]) -> int:
    months = set()
    for s, e in intervals:
        months.update(range(s, e + 1))
    return len(months)

# ------------------------------------------------------------------ facts

_INTERN = re.compile(r"intern|trainee|apprentice|freelanc|part[- ]time|volunteer", re.I)
_EDU_WORDS = re.compile(r"b\.?tech|b\.?e\b|bca|b\.?sc|b\.?com|bba|mba|mca|m\.?tech|class|school|college|university|"
                        r"institute|cgpa|gpa|hsc|ssc|12th|10th|diploma|degree|bachelor|master", re.I)
_YEARS_TEXT = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:work\s*|professional\s*|industry\s*)?(?:experience|exp)", re.I)


@dataclass
class ResumeFacts:
    lines: list[str]
    sections: dict[str, list[str]]
    ft_months: int = 0
    intern_months: int = 0
    exp_evidence: list[str] = field(default_factory=list)
    stated_years: float | None = None        # "3 years of experience" written in text
    grad_year: int | None = None
    grad_evidence: str = ""
    degrees: list[str] = field(default_factory=list)
    degree_evidence: str = ""
    city: str | None = None
    city_evidence: str = ""
    relocate: bool = False


def join_wrapped(lines: list[str]) -> list[str]:
    """Re-join lines that a PDF column wrap split in the middle of a date range ("Sep'21 -" / "Nov'23")."""
    out: list[str] = []
    for l in lines:
        
        # the break can fall on either side of the dash: "Sep'21 -" / "Nov'23"  or  "| 10/2025" / "- 01/2026"
        if out and (re.search(r"(-|–|—|\bto)\s*$", out[-1]) or (re.match(r"\s*(-|–|—|to\b)\s*\S", l) and re.search(r"\d{2,4}\s*$", out[-1]))):
            out[-1] = out[-1].rstrip() + " " + l.strip()
        
        else:
            out.append(l)
    return out


def resume_facts(lines: list[str], ref: date = REF_DATE) -> ResumeFacts:
    lines = join_wrapped(lines)
    secs = split_resume(lines)
    f = ResumeFacts(lines=lines, sections=secs)

    # ---- experience: date ranges inside the experience section (or anywhere outside education/projects)
    exp_lines = secs.get("experience")
    cand = exp_lines if exp_lines else [l for k, ls in secs.items() if k not in ("education", "projects") for l in ls]
    ft, it = [], []
    prev, prev2 = "", ""
    exp_heading_intern = False
    for line in cand:
        rs = ranges_in(line, ref)
        if rs and not (exp_lines is None and _EDU_WORDS.search(line)):
            prefix = line[:RANGE_RE.search(line).start()]
            # look at the line(s) above only when this line is wrapped continuation ("Labs | Jan'21 - Mar'21"
            # or a date on its own line). Two lines up only if the line above is the second half of a wrapped
            # title (no "|") -- never a bullet of the previous ("mentored 2 interns ...").
            above = prev
            if "|" not in prev and "|" in prev2:
                above = prev2 + " " + prev
            intern = bool(_INTERN.search(line) or (len(prefix.split()) <= 3 and _INTERN.search(above)))
            (it if intern else ft).extend(rs)
            f.exp_evidence.append(line)
        prev2, prev = prev, line

    f.ft_months, f.intern_months = _months(ft), _months(it)
    m = _YEARS_TEXT.search(" ".join(secs.get("summary", []) + secs.get("header", [])))
    if m:
        f.stated_years = float(m.group(1))

    # ---- education: degree + graduation year
    edu = secs.get("education", []) or [l for l in lines if _EDU_WORDS.search(l)]
    best_level, best_year = -1, None
    for i, line in enumerate(edu):
        degs = degree_mentions(line)
        ctx = " ".join(edu[i:i + 4]) # degree line + up to 3 wrapped lines (two-column PDFs)
        years = [int(y) for y in re.findall(r"(?<!\d)(20[0-4]\d)(?!\d)", ctx)]
        for d in degs:
            lvl = LEVEL_RANK[DEGREES[d][1]]
            if lvl > best_level:
                best_level = lvl
                f.degree_evidence = line
                yr = None
                mm = re.search(r"(?:class of|batch|expected|graduating|graduation|passing year|pass ?out)\D{0,12}(20\d\d)", ctx, re.I)
                if mm:
                    yr = int(mm.group(1))
                elif years:
                    yr = max(years)
                best_year = yr
                f.grad_evidence = ctx if yr else ""
            if d not in f.degrees:
                f.degrees.append(d)
    if best_year is None:
        mm = re.search(r"(?:class of|batch|graduating in|expected graduation|pass ?out)\D{0,12}(20\d\d)", " ".join(lines), re.I)
        if mm:
            best_year = int(mm.group(1))
            f.grad_evidence = mm.group(0)
    f.grad_year = best_year

    # ---- location
    header = secs.get("header", [])[:8]
    loc_lines = [l for l in lines if re.match(r"^\s*(location|address|city|current location|rehta hoon|based in)\b", l, re.I)]
    for l in loc_lines + header:
        cs = find_cities(l)
        if cs:
            f.city, f.city_evidence = cs[0], l
            break
    f.relocate = bool(re.search(r"relocat|anywhere in india|open to (work )?anywhere|kahin bhi|pan[- ]india", " ".join(lines), re.I))
    return f
