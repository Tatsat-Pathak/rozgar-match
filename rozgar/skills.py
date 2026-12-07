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


def find_in_line(line: str) -> list[tuple[str, str]]:
    """Return (canonical, alias) pairs found in a single line."""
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


STUFF_BLOCK_MIN = 25   # a block of list-like lines with >= 25 skill keywords is treated as a keyword dump


def _blocks(lines: list[str]) -> list[list[int]]:
    """Group consecutive list-like lines (a wrapped skills block) into blocks of line indices."""
    blocks, cur = [], []
    for i, l in enumerate(lines):
        short_tail = len(l.split()) <= 6 and not l.rstrip().endswith(".") and find_in_line(l)
        if is_list_line(l) or (cur and (len(find_in_line(l)) >= 3 or short_tail)):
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
        if len(kw) >= STUFF_BLOCK_MIN or (len(kw) >= 8 and len(set(kw)) <= len(kw) / 2):
            stuffed.update(b)
            out.stuffing = True
            out.stuffing_reasons.append(f"a skills block lists {len(kw)} keywords ({len(set(kw))} distinct)")

    # 2) evidence from normal lines; prefer a sentence (project / experience) over a skills list
    for i, (line, f) in enumerate(zip(clean, found)):
        if i in stuffed:
            continue
        ctx = not is_list_line(line)
        for canon, _ in f:
            hit = out.hits.get(canon)
            if hit is None:
                out.hits[canon] = SkillHit(canon, line, ctx)
            else:
                hit.count += 1
                if ctx and not hit.in_context:
                    hit.evidence, hit.in_context = line, True

    # 3) a skill phrase split across two lines by PDF wrapping ("Data" / "Analysis");
    #    only skills no single line contains; evidence is the two lines joined
    for i in range(len(clean) - 1):
        if i in stuffed or i + 1 in stuffed:
            continue
        a, b = clean[i], clean[i + 1]
        for canon, _ in find_in_line(a + " " + b):
            if canon not in out.hits:
                out.hits[canon] = SkillHit(canon, a + " " + b, not (is_list_line(a) or is_list_line(b)))

    out.unverified = sorted({c for i in stuffed for c, _ in found[i]} - set(out.hits))
    rep = [c for c, n in counts.items() if n >= 8]  # warning only; does not change matching
    if rep:
        out.stuffing = True
        out.stuffing_reasons.append("repeated many times: " + ", ".join(sorted(rep)[:5]))
    return out


_GOOD_TO_HAVE = re.compile(r"good to have|nice to have|preferred|bonus|plus\b|added advantage|not required", re.I)


def extract_jd_skills(jd) -> dict[str, str]:
    """JD skills -> 'required' | 'good_to_have'. jd is a ParsedJD (see jd.py)."""
    out: dict[str, str] = {}
    for sec_name, lines in jd.sections.items():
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


def find_phrase(lines: list[str], phrase: str) -> str | None:
    """First resume line containing the phrase as whole words (any case); that line is the evidence."""
    pat = _compile(phrase.lower())
    for line in lines:
        if line.strip() and pat.search(line):
            return line.strip()
    return None

def is_soft(skill: str) -> bool:
    return skill in SOFT_SKILLS
