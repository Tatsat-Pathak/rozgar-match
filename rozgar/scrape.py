"""Collect real entry-level job descriptions from rozgarjobs.in (public pages).

How a job page is built (checked on live pages, Dec 2026):
  * <script type="application/ld+json"> JobPosting: title, company, datePosted, validThrough, employmentType,
    jobLocation, jobLocationType (TELECOMMUTE = remote), experienceRequirements.monthsOfExperience, skills.
  * <dl class="facts">: Company, Role, Location, Work mode, Job type, Experience ("1-3 years"),
    Salary / stipend, Skills, Posted on, Status, Job ID.
  * <div class="jd">: a summary <p class="lede">, then <section><h3>What you need</h3><ul><li>...</li></ul></section>
    for each section (What you will do / What you need / Good to have / Eligibility / Pay and perks / How to apply).
  * Not used: the FAQ ("Questions about this job"), "Apply for ..." boxes, and widgets drawn by JavaScript.

Job URLs come from /sitemap.xml (robots.txt allows everything except admin/auth paths). Listing pages are a
fallback. Requests are spaced 1.5 s apart and send an identifying User-Agent. Every page's raw HTML is saved,
so parsing can be re-run later without touching the site.

Usage:
  uv run python -m rozgar.scrape                 # fetch up to --max JDs (resumable: skips ids already saved)
  uv run python -m rozgar.scrape --max 5         # quick test
  uv run python -m rozgar.scrape --reparse       # rebuild data/jds.jsonl from data/raw_html (no network)
Outputs: data/raw_html/<id>.html, data/jds.jsonl, data/scrape_log.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib import robotparser
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

BASE = "https://www.rozgarjobs.in"
UA = "RozgarMatch-take-home/1.0 (job-matching assignment for Rozgar; 1 request / 1.5 s)"
DELAY_S = 1.5
DATA = Path("data")
RAW = DATA / "raw_html"
JOB_RE = re.compile(r"/job/([a-z0-9\-]+)-(\d+)/?$")
FALLBACK_LISTINGS = ["/", "/jobs/india", "/internships-in-india", "/remote-fresher-jobs", "/fresher-jobs-in-bangalore"]
SKIP_SECTIONS = ("how to apply",)          # Rozgar's own process note, not part of the job's requirements
MIN_TEXT_CHARS = 300                        # anything shorter is not a usable JD
REQUIREMENT_SECTIONS = ("what you need", "eligibility", "requirements", "qualifications")


def usable_reason(rec: dict) -> str | None:
    """Why a parsed page is NOT a usable JD, or None if it is.
    A JD must state requirements: a Skills fact or a requirements section. Otherwise there is
    nothing to match a resume against (e.g. a two-line company blurb)."""
    if len(rec["text"]) < MIN_TEXT_CHARS:
        return "too short"
    has_req = any(k.lower() in REQUIREMENT_SECTIONS and v for k, v in rec["sections"].items())
    if not rec["facts"].get("Skills") and not has_req:
        return "states no skills or requirements"
    return None


# ------------------------------------------------------------------ parsing (pure functions, unit-tested)

def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def _jsonld(soup: BeautifulSoup, typ: str) -> dict | None:
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            obj = json.loads(s.string or "")
        except json.JSONDecodeError:
            continue
        for o in obj if isinstance(obj, list) else [obj]:
            if isinstance(o, dict) and o.get("@type") == typ:
                return o
    return None


def _sections_from_description(html: str) -> dict[str, list[str]]:
    """Fallback: the JSON-LD description uses <p>Heading:</p><ul><li>..</li></ul>."""
    soup = BeautifulSoup(html, "html.parser")
    secs: dict[str, list[str]] = {}
    cur = "About the role"
    for el in soup.find_all(["p", "li"]):
        t = _clean(el.get_text(" "))
        if not t:
            continue
        if el.name == "p" and t.endswith(":") and len(t) < 60:
            cur = t[:-1]
            continue
        secs.setdefault(cur, []).append(t)
    return secs


def parse_job(html: str, url: str) -> dict:
    """Turn one job page into a record. Raises ValueError if the page is not a job posting."""
    soup = BeautifulSoup(html, "html.parser")
    jp = _jsonld(soup, "JobPosting")
    # the page states its own address; prefer it over the url we were given (re-parsing may not know it)
    canon = soup.find("link", rel="canonical")
    if canon and canon.get("href") and JOB_RE.search(urlparse(canon["href"]).path):
        url = canon["href"]
    elif jp and jp.get("url"):
        url = jp["url"]
    m = JOB_RE.search(urlparse(url).path)
    jid = int(m.group(2)) if m else int((jp or {}).get("identifier", {}).get("value", 0))

    # quick facts: <dl class="facts"><div><dt>Label</dt><dd>Value</dd></div>...
    facts: dict[str, str] = {}
    dl = soup.find("dl", class_="facts")
    if dl:
        for dt in dl.find_all("dt"):
            dd = dt.find_next_sibling("dd")
            if dd:
                facts[_clean(dt.get_text())] = _clean(dd.get_text(" "))

    # description sections: <div class="jd"> <p class="lede"> + <section><h3>..</h3><ul><li>..
    sections: dict[str, list[str]] = {}
    jd_div = soup.find("div", class_="jd")
    if jd_div:
        lede = jd_div.find("p", class_="lede", recursive=False)
        if lede:
            sections["About the role"] = [_clean(lede.get_text(" "))]
        for sec in jd_div.find_all("section"):
            h = sec.find("h3")
            if not h:
                continue
            items = [_clean(x.get_text(" ")) for x in sec.find_all(["li", "p"])]
            sections[_clean(h.get_text())] = [x for x in items if x]
    elif jp and jp.get("description"):
        sections = _sections_from_description(jp["description"])
    sections = {k: v for k, v in sections.items() if v and k.lower() not in SKIP_SECTIONS}

    if not jp and not sections:
        raise ValueError("no JobPosting JSON-LD and no description sections")

    jp = jp or {}
    addr = ((jp.get("jobLocation") or {}).get("address") or {}) if isinstance(jp.get("jobLocation"), dict) else {}
    # fill facts the page did not render from JSON-LD, so downstream code always finds the same keys
    facts.setdefault("Role", jp.get("title", ""))
    facts.setdefault("Company", (jp.get("hiringOrganization") or {}).get("name", ""))
    facts.setdefault("Location", ", ".join(x for x in (addr.get("addressLocality"), addr.get("addressCountry")) if x))
    if jp.get("jobLocationType") == "TELECOMMUTE":
        facts.setdefault("Work mode", "Remote")
    if jp.get("employmentType"):
        facts.setdefault("Job type", {"INTERN": "Internship", "FULL_TIME": "Full-time", "PART_TIME": "Part-time",
                                      "CONTRACTOR": "Contract"}.get(jp["employmentType"], jp["employmentType"]))
    months = ((jp.get("experienceRequirements") or {}).get("monthsOfExperience"))
    if months is not None:
        facts.setdefault("Experience", f"{months} months")
    if jp.get("skills"):
        facts.setdefault("Skills", jp["skills"])
    facts = {k: v for k, v in facts.items() if v}

    title = facts.get("Role") or jp.get("title") or _clean((soup.find("h1") or soup).get_text(" "))[:80]
    keep_facts = ["Company", "Location", "Work mode", "Job type", "Experience", "Salary / stipend", "Skills"]
    lines = [title] + [f"{k}: {facts[k]}" for k in keep_facts if k in facts]
    for k, v in sections.items():
        lines += [k] + v
    return {
        "id": jid,
        "url": url,
        "title": title,
        "company": facts.get("Company", ""),
        "facts": facts,
        "sections": sections,
        "experience": normalise_experience(facts.get("Experience", "")),
        "date_posted": jp.get("datePosted"),
        "valid_through": jp.get("validThrough"),
        "text": "\n".join(lines),
    }


def normalise_experience(raw: str) -> dict:
    """One canonical form for the many ways JDs write experience.

    "Fresher", "Freshers", "0-1 Years", "0-1 years" -> {"min_months": 0, "max_months": 12, "label": "0-1 years"}
    The raw string is kept next to it, so a wrong rule can be fixed and re-applied with --reparse.
    Assumption: "Fresher(s)" means 0-1 years (same as the parser used for eligibility).
    """
    from .jd import parse_experience
    lo, hi, _ = parse_experience(raw or "")
    lo = round(lo) if lo is not None else None          # months as whole numbers ("0.6 years" -> 7)
    hi = round(hi) if hi is not None else None
    if lo is None:
        return {"raw": raw, "min_months": None, "max_months": None, "label": "not stated"}

    def fmt(m):
        return f"{m / 12:g}" if m % 12 == 0 else None
    if hi is None:
        label = f"{fmt(lo)}+ years" if fmt(lo) else f"{lo:g}+ months"
    elif fmt(lo) is not None and fmt(hi) is not None:
        label = f"{fmt(lo)}-{fmt(hi)} years"
    else:
        label = f"{lo:g}-{hi:g} months"
    return {"raw": raw, "min_months": lo, "max_months": hi, "label": label}


def job_urls_from_sitemap(xml: str) -> list[str]:
    urls = re.findall(r"<loc>\s*(https?://[^<\s]+/job/[^<\s]+)\s*</loc>", xml)
    return sorted({u.replace("://rozgarjobs.in", "://www.rozgarjobs.in") for u in urls},
                  key=lambda u: -int(JOB_RE.search(urlparse(u).path).group(2)))


def job_urls_from_html(html: str, base: str) -> set[str]:
    out = set()
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        u = urljoin(base, a["href"]).split("#")[0].split("?")[0]
        if JOB_RE.search(urlparse(u).path) and "rozgarjobs.in" in urlparse(u).netloc:
            out.add(u.replace("://rozgarjobs.in", "://www.rozgarjobs.in"))
    return out


def text_hash(rec: dict) -> str:
    # duplicates = same company + same requirement text (re-posts get a new id)
    body = rec["company"].lower() + "\n" + "\n".join(
        l for k, v in rec["sections"].items() if k != "About the role" for l in v).lower()
    return hashlib.sha1(body.encode()).hexdigest()


# ------------------------------------------------------------------ network

class Fetcher:
    def __init__(self):
        import requests
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.last = 0.0
        self.rp = robotparser.RobotFileParser(BASE + "/robots.txt")
        try:
            self.rp.read()
        except Exception as e:  # noqa: BLE001
            print("could not read robots.txt:", e)
            self.rp = None

    def get(self, url: str) -> tuple[int, str]:
        if self.rp and not self.rp.can_fetch(UA, url):
            print("  robots.txt disallows", url)
            return 0, ""
        wait = DELAY_S - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        for attempt in range(3):
            try:
                r = self.s.get(url, timeout=25)
                if r.status_code in (429, 503):
                    time.sleep(10 * (attempt + 1))
                    continue
                return r.status_code, r.text
            except Exception as e:  # noqa: BLE001
                print("  !", url, e)
                time.sleep(5)
        return 0, ""


def load_existing(path: Path) -> dict[int, dict]:
    """Read jds.jsonl. Also accepts a file an editor has pretty-printed (objects spread over many lines)."""
    if not path.exists():
        return {}
    txt, dec, out, i = path.read_text(encoding="utf-8"), json.JSONDecoder(), {}, 0
    while True:
        while i < len(txt) and txt[i] in " \t\r\n":
            i += 1
        if i >= len(txt):
            return out
        obj, i = dec.raw_decode(txt, i)
        out[obj["id"]] = obj


def save_all(path: Path, recs: dict[int, dict]) -> None:
    """Two files with the same content:
    jds.jsonl          one record per line -- what the code reads (do not reformat it)
    jds_readable.json  indented JSON array  -- for people reading the data (never read by code)"""
    rows = [recs[jid] for jid in sorted(recs, reverse=True)]
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    path.with_name(path.stem + "_readable.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def scrape(max_jds: int, out: Path) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    f = Fetcher()
    log = {"started": datetime.now(timezone.utc).isoformat(), "user_agent": UA, "delay_s": DELAY_S,
           "status": Counter(), "skipped": []}

    st, xml = f.get(BASE + "/sitemap.xml")
    urls = job_urls_from_sitemap(xml) if st == 200 else []
    log["source"] = f"sitemap.xml ({len(urls)} job urls)"
    if len(urls) < max_jds:  # fallback / top-up from listing pages
        extra = set()
        for p in FALLBACK_LISTINGS:
            s2, h = f.get(BASE + p)
            if s2 == 200:
                extra |= job_urls_from_html(h, BASE + p)
        urls += sorted(extra - set(urls), key=lambda u: -int(JOB_RE.search(urlparse(u).path).group(2)))
        log["source"] += f" + listing pages ({len(extra)} urls)"
    print(log["source"])

    recs = load_existing(out)
    hashes = {text_hash(r): r["id"] for r in recs.values()}
    print(f"already have {len(recs)} JDs")
    for u in urls:
        if len(recs) >= max_jds:
            break
        jid = int(JOB_RE.search(urlparse(u).path).group(2))
        if jid in recs:
            continue
        st, html = f.get(u)
        log["status"][str(st)] += 1
        if st != 200:
            log["skipped"].append({"url": u, "reason": f"HTTP {st}"})
            continue
        (RAW / f"{jid}.html").write_text(html, encoding="utf-8")
        try:
            rec = parse_job(html, u)
        except ValueError as e:
            log["skipped"].append({"url": u, "reason": str(e)})
            continue
        rec["fetched_at"] = datetime.now(timezone.utc).isoformat()
        h = text_hash(rec)
        why = usable_reason(rec)
        if why:
            log["skipped"].append({"url": u, "id": jid, "reason": why})
        elif h in hashes:
            log["skipped"].append({"url": u, "id": jid, "reason": f"duplicate of {hashes[h]}"})
        else:
            hashes[h] = jid
            recs[jid] = rec
            save_all(out, recs)  # save after every page so an interrupted run loses nothing
            print(f"{len(recs):4d}  {jid:5d}  {rec['title'][:45]:45s} {rec['facts'].get('Location', '')[:25]}")
    log["finished"] = datetime.now(timezone.utc).isoformat()
    log["n_jds"] = len(recs)
    (DATA / "scrape_log.json").write_text(json.dumps(log, indent=1))
    print(f"done: {len(recs)} JDs in {out}  (skipped {len(log['skipped'])}, see data/scrape_log.json)")


def reparse(out: Path) -> None:
    old = load_existing(out)
    recs, hashes = {}, {}
    for p in sorted(RAW.glob("*.html"), key=lambda x: -int(x.stem)):
        jid = int(p.stem)
        url = old.get(jid, {}).get("url", f"{BASE}/job/x-{jid}")
        try:
            rec = parse_job(p.read_text(encoding="utf-8"), url)
        except ValueError:
            continue
        rec["id"] = jid
        # download time: from the previous jds.jsonl if present, else the saved HTML file's modification time
        rec["fetched_at"] = old.get(jid, {}).get("fetched_at") or \
            datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()
        h = text_hash(rec)
        if usable_reason(rec) is None and h not in hashes:
            hashes[h] = jid
            recs[jid] = rec
    save_all(out, recs)
    print(f"re-parsed {len(recs)} JDs from {RAW} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=230, help="stop after this many usable JDs")
    ap.add_argument("--out", default=str(DATA / "jds.jsonl"))
    ap.add_argument("--reparse", action="store_true", help="rebuild jds.jsonl from saved raw HTML (no network)")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    reparse(Path(a.out)) if a.reparse else scrape(a.max, Path(a.out))


if __name__ == "__main__":
    main()
