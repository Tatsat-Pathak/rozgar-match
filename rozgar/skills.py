"""Skill extraction and evidence matching.

Design rule: a skill is reported as "matched" ONLY if a resume line literally
contains one of its aliases. The evidence returned is that exact line. This makes
hallucinated matches impossible by construction, except for alias false positives
(e.g. "Go" used as a verb), which the eval still measures.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .taxonomy import AMBIGUOUS, PROSE_OK, SKILLS, SOFT_SKILLS

CASE_SENSITIVE = {"C", "R", "Go"}
# characters that may not touch an alias on either side
_LEFT = r"(?<![A-Za-z0-9+#.])"
_RIGHT = r"(?![A-Za-z0-9+#])"
_RIGHT_STRICT = r"(?![A-Za-z0-9+#\-'])"


def _compile(alias: str) -> re.Pattern:
    body = re.escape(alias).replace(r"\ ", r"[\s\-]?")
    if alias in CASE_SENSITIVE:
        return re.compile(_LEFT + body + _RIGHT_STRICT)
    # aliases starting with "." (".net") must not be glued to a word on the left
    return re.compile(_LEFT + body + _RIGHT, re.IGNORECASE)


_PATTERNS: list[tuple[str, str, re.Pattern]] = []
for canon, aliases in SKILLS.items():
    extra = [] if canon in CASE_SENSITIVE else [canon.lower()]
    for a in sorted(set(aliases + extra), key=len, reverse=True):
        _PATTERNS.append((canon, a, _compile(a)))
_PATTERNS.sort(key=lambda t: len(t[1]), reverse=True)  # longest alias first: "next.js" before "js"
_CANON_LOWER = {c.lower(): c for c in SKILLS}
_ALIAS_TO_CANON = {a.lower(): c for c, al in SKILLS.items() for a in al} | _CANON_LOWER

_AMB = {a.lower() for a in AMBIGUOUS}
_LIST_SEP = re.compile(r"[,|•·;/]")
_LANG_CTX = re.compile(r"^\s*(programming|language|lang)\b", re.I)


def canonicalize(name: str) -> str | None:
    """Map any free-text skill name (e.g. from an LLM or a labeller) to a canonical skill."""
    n = name.strip().lower().rstrip(".")
    return _ALIAS_TO_CANON.get(n)


def is_list_line(line: str) -> bool:
    """A skills-style line: several separators, or a 'Skills:' style prefix."""
    if re.match(r"^\s*(technical\s+)?(skills|tools|technologies|tech stack|languages|keywords)\s*[:\-]", line, re.I):
        return True
    return len(_LIST_SEP.findall(line)) >= 2


# web addresses: "github.com/neha" or "https://..." must not count as the skill Git, so they are blanked
# (same length, so positions and the verbatim evidence line are unchanged)
_URL = re.compile(r"https?://\S+|\b[\w.-]+\.(?:com|in|io|dev|org|me|app)(?:/\S*)?", re.I)


def _mask_urls(line: str) -> str:
    return _URL.sub(lambda m: " " * len(m.group()), line)


def find_in_line(line: str) -> list[tuple[str, str]]:
    """Return (canonical, alias) pairs found in a single line."""
    line = _mask_urls(line)
    found = []
    taken: list[tuple[int, int]] = []
    listy = is_list_line(line)
    for canon, alias, pat in _PATTERNS:
        for m in pat.finditer(line):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue  # overlapping a longer alias already matched (e.g. "react native" vs "react")
            amb = alias.lower() in _AMB or alias in CASE_SENSITIVE
            if amb and alias.lower() not in PROSE_OK:
                if not (listy or _LANG_CTX.match(line[e:])):
                    continue
            taken.append((s, e))
            found.append((canon, alias))
    return found


@dataclass
class SkillHit:
    skill: str
    evidence: str          # exact resume line
    in_context: bool       # appears in a non-list line (project / experience sentence)
    count: int = 1


@dataclass
class ResumeSkills:
    hits: dict[str, SkillHit] = field(default_factory=dict)
    stuffing: bool = False
    stuffing_reasons: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)   # skills seen only in a keyword dump
    stuffed_lines: list[str] = field(default_factory=list)   # the keyword-dump lines themselves (not evidence)


STUFF_LINE_MIN = 18    # one line naming >= 18 skill keywords is a keyword dump
STUFF_BLOCK_MIN = 40   # so is a block of consecutive list-like lines with >= 40 (a normal grouped skills section has 15-30)


_BULLET = re.compile(r"^\s*(?:[•\u2022\u25cf\u25aa\-–*]|\(cid:\d+\))\s+")


def _is_prose(line: str) -> bool:
    """A wrapped sentence: long, mostly ordinary words, few skill names (a keyword dump is the opposite).
    Lines with a 'Skills:' style prefix are never prose."""
    words = line.split()
    if len(words) < 10 or re.match(r"^\s*[A-Za-z &/]{2,30}:", line):
        return False
    parts = [p for p in re.split(r"[,;|•·]", line) if p.strip()]
    mostly_phrases = sum(len(p.split()) <= 3 for p in parts) < 0.5 * len(parts)
    sentence = bool(re.search(r"[a-z0-9%)]\. [A-Z]|\b(I|my|we|our)\b", line))   # a full stop mid-line, or first person
    return (mostly_phrases or sentence) and len(find_in_line(line)) / len(words) < 0.3


def _blocks(lines: list[str]) -> list[list[int]]:
    """Group consecutive list-like lines (a wrapped skills block) into blocks of line indices."""
    blocks, cur = [], []
    for i, l in enumerate(lines):
        if _BULLET.match(l):   # a bullet sentence (project / experience) is never part of a keyword block
            if cur:
                blocks.append(cur)
            cur = []
            continue
        if _is_prose(l):        # a wrapped sentence (e.g. a summary) with a few commas is not a keyword list
            if cur:
                blocks.append(cur)
            cur = []
            continue
        kws = find_in_line(l)
        short_tail = len(l.split()) <= 6 and not l.rstrip().endswith(".") and kws
        dense = len(kws) >= STUFF_LINE_MIN      # a run of keywords with no separators at all is still a list
        if ((is_list_line(l) or dense) and kws) or (cur and (len(kws) >= 3 or short_tail)):
            cur.append(i)
        else:
            if cur:
                blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def extract_resume_skills(lines: list[str]) -> ResumeSkills:
    out = ResumeSkills()
    clean = [l.strip() for l in lines if l.strip()]
    found = [find_in_line(l) for l in clean]
    counts: Counter = Counter(c for f in found for c, _ in f)

    # 1) keyword dumps: skills that appear ONLY inside a dump are not trusted as evidence
    stuffed: set[int] = set()
    for b in _blocks(clean):
        kw = [c for i in b for c, _ in found[i]]
        per_line = max(len(found[i]) for i in b)
        if len(kw) >= STUFF_BLOCK_MIN or per_line >= STUFF_LINE_MIN or (len(kw) >= 8 and len(set(kw)) <= len(kw) / 2):
            stuffed.update(b)
            out.stuffing = True
            out.stuffing_reasons.append(f"a skills block lists {len(kw)} keywords ({len(set(kw))} distinct)")

    # 2) a skill phrase split across two lines by PDF wrapping ("Data" / "Analysis", "React" / "Native"):
    #    found on the joined pair, evidence is the two lines joined. The words it uses at the end of one line
    #    and the start of the next are blanked before step 3, so a half ("React", "Operations") is not
    #    counted again as a skill of its own.
    split_hits: list[tuple[str, str, bool]] = []
    masked = list(clean)
    for i in range(len(clean) - 1):
        if i in stuffed or i + 1 in stuffed:
            continue
        a, b = clean[i], clean[i + 1]
        for canon, alias in find_in_line(a + " " + b):
            # the phrase must really cross the line break; otherwise a word inside one line ("REST" in
            # "Django REST Framework") could match only because the OTHER line made the pair look like a list
            if alias.lower() in a.lower() or alias.lower() in b.lower():
                continue
            split_hits.append((canon, a + " " + b, not (is_list_line(a) or is_list_line(b))))
            # blank the two halves (hyphens compared as spaces: "Object-" "Oriented" vs "object oriented")
            words = alias.lower().replace("-", " ").split()
            al, bl = a.lower().replace("-", " "), b.lower().replace("-", " ")
            for k in range(1, len(words)):           # alias = words[:k] at the end of a + words[k:] at the start of b
                head, tail = " ".join(words[:k]), " ".join(words[k:])
                if al.rstrip(" ,;").endswith(head) and bl.lstrip(" ,;").startswith(tail):
                    ea = al.rstrip(" ,;").rfind(head)
                    sb = bl.find(tail)
                    masked[i] = masked[i][:ea] + " " * (len(masked[i]) - ea)
                    masked[i + 1] = " " * (sb + len(tail)) + masked[i + 1][sb + len(tail):]
                    break

    # 3) evidence from normal lines; prefer a sentence (project / experience) over a skills list
    for i, line in enumerate(clean):
        if i in stuffed:
            continue
        ctx = not is_list_line(line)
        for canon, _ in (find_in_line(masked[i]) if masked[i] != line else found[i]):
            hit = out.hits.get(canon)
            if hit is None:
                out.hits[canon] = SkillHit(canon, line, ctx)
            else:
                hit.count += 1
                if ctx and not hit.in_context:
                    hit.evidence, hit.in_context = line, True
    for canon, ev, ctx in split_hits:
        if canon not in out.hits:
            out.hits[canon] = SkillHit(canon, ev, ctx)
        else:
            out.hits[canon].count += 1

    out.unverified = sorted({c for i in stuffed for c, _ in found[i]} - set(out.hits))
    out.stuffed_lines = [clean[i] for i in sorted(stuffed)]
    # warning only; does not change matching. Counted in keyword-style lines only: a real resume names its
    # main skill in many sentences (an operations resume says "operations" a lot), which is not stuffing.
    list_counts = Counter(c for l, f in zip(clean, found) if is_list_line(l) and not _is_prose(l) for c, _ in f)
    in_one_line = {c for l, f in zip(clean, found) if is_list_line(l) and not _is_prose(l)
                   for c, n in Counter(c for c, _ in f).items() if n >= 3}
    rep = sorted(in_one_line | {c for c, n in list_counts.items() if n >= 10})
    if rep:
        out.stuffing = True
        out.stuffing_reasons.append("repeated many times: " + ", ".join(sorted(rep)[:5]))
    return out


_GOOD_TO_HAVE = re.compile(r"good to have|nice to have|preferred|bonus|plus\b|added advantage|not required", re.I)


_REQUIREMENT_SECTION = re.compile(r"need|require|qualif|eligib|must have|who can apply|skills", re.I)


def extract_jd_skills(jd) -> dict[str, str]:
    """JD skills -> 'required' | 'good_to_have'. jd is a ParsedJD (see jd.py).

    Required = the JD's Skills field + requirement sections ("What you need", "Eligibility"...).
    Good to have = "Good to have" sections or lines ("... is a plus").
    Duties ("What you will do") and the company blurb are NOT read: they name tools the team uses,
    not what a fresher must already know. Only if a JD has no Skills field and no requirement or
    good-to-have section at all are all its sections read."""
    out: dict[str, str] = {}
    keep = [k for k in jd.sections if _REQUIREMENT_SECTION.search(k) or _GOOD_TO_HAVE.search(k)]
    sections = {k: jd.sections[k] for k in keep} if (keep or jd.facts_skills) else jd.sections
    for sec_name, lines in sections.items():
        sec_nice = bool(_GOOD_TO_HAVE.search(sec_name))
        for line in lines:
            nice = sec_nice or bool(_GOOD_TO_HAVE.search(line))
            for canon, _ in find_in_line(line):
                prio = "good_to_have" if nice else "required"
                if out.get(canon) != "required":
                    out[canon] = prio
    for s in jd.facts_skills:
        c = canonicalize(s)
        if c is None:
            found = find_in_line(s)
            for canon, _ in found:
                out.setdefault(canon, "required")
            if not found and (ov := open_vocab_item(s)):
                out.setdefault(ov, "required")  # not on the skill list: kept as the JD wrote it
        else:
            out[c] = "required"  # listed in the JD's own "Skills" fact => required
    return out


# ---------------- Skills-field fallback ("open vocabulary") ----------------
# The skill list can never contain every tool (Snowflake, MuleSoft, ABAP...). A JD's own Skills field
# names them, so an entry that is not on the list is still treated as a skill, matched by its exact
# phrase in the resume. Evidence is still a real resume line, so nothing can be invented.
_VAGUE_ITEM = re.compile(
    r"\b(skills?|mindset|attention|ability|abilities|awareness|knowledge|understanding|concepts?|"
    r"principles?|fundamentals|basics)\b|^(software (development|engineering|design|maintenance|optimization)|"
    r"computer science|ai|artificial intelligence|programming|coding|mathematics|engineering|technology)$", re.I)


def open_vocab_item(item: str) -> str | None:
    """A Skills-field entry that is not on the skill list but names a concrete skill; None otherwise."""
    t = re.sub(r"\s+", " ", item).strip(" .")
    if not t or len(t) >= 30 or len(t.split()) > 4:  # Rozgar cuts long entries at 30 chars ("...schedul")
        return None
    if _VAGUE_ITEM.search(t):  # "Strong attention to detail", "Software development"
        return None
    return t


# place names that contain a skill word: "Tamil Nadu State Board" does not mean the person knows Tamil
_PLACE_NAMES = re.compile(r"\btamil\s+nadu\b", re.I)


def find_phrase(lines: list[str], phrase: str) -> str | None:
    """First resume line containing the phrase as whole words (any case); that line is the evidence."""
    if phrase.isupper() and len(phrase) <= 5:
        # short acronym (CAN, ATE, UI, MES): exact case only, so "I can work" never counts as the skill CAN
        pat = re.compile(_LEFT + re.escape(phrase) + _RIGHT_STRICT)
    else:
        pat = _compile(phrase.lower())
    for line in lines:
        if line.strip() and pat.search(_PLACE_NAMES.sub(" ", _mask_urls(line))):
            return line.strip()
    return None


def is_soft(skill: str) -> bool:
    return skill in SOFT_SKILLS
