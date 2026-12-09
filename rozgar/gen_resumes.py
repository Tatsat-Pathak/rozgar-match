"""Synthetic fresher resumes with known ground truth.

Every name, college, company, email and phone number is generated from the word
lists below; no real person's resume or details are used. Phone numbers use the
reserved-looking "+91 00000 0xxxx" pattern so they cannot be a real number.

Realism from the TRAINING JDs only (never gold / validation / adversarial):
  * role mix      -- resumes per role family follow the training JDs' family counts (+1 smoothing,
                     so rare families such as design still get a few resumes as realistic mismatches)
  * cities        -- 60% drawn from where the training JDs are located, 40% from any city
  * long-tail     -- about half the resumes also show 1-2 tools from data/longtail_skills.json
                     (e.g. ClickHouse, Katalon Studio), sometimes without the vendor word ("Vertex AI")
  * splits        -- resumes are made per split (150 train / 50 val / 60 gold) and are only ever paired
                     with JDs of their own split; each split's role mix follows its own JDs
  * targeted      -- half the resumes are built around one JD of their own split and show 40-100%
                     of its required skills, like a candidate who prepared for that kind of job
  * experience    -- 25% juniors (1-2.5 years), because ~37% of training JDs ask for 1+ years

Usage: uv run python -m rozgar.gen_resumes --n 260 --seed 7
Writes data/resumes/resumes.jsonl (+ resumes_readable.json) and data/resumes/pdf/<id>.pdf
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .io_utils import read_jsonl, write_jsonl
from .resume import REF_DATE
from .taxonomy import CITIES, FAMILIES, SKILLS

FIRST = ["Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan", "Rohan", "Kabir",
         "Ananya", "Diya", "Saanvi", "Aadhya", "Kavya", "Pari", "Myra", "Riya", "Ira", "Meera", "Tanvi", "Neha",
         "Harsh", "Yash", "Dev", "Kunal", "Nikhil", "Pooja", "Sneha", "Mihir", "Jay", "Aisha", "Zoya", "Farhan",
         "Imran", "Simran", "Gurpreet", "Lakshmi", "Karthik", "Vignesh", "Priya", "Divya", "Rahul", "Manav", "Tara"]
LAST = ["Sharma", "Verma", "Patel", "Shah", "Mehta", "Iyer", "Nair", "Reddy", "Rao", "Gupta", "Singh", "Khan",
        "Joshi", "Desai", "Kulkarni", "Pillai", "Das", "Bose", "Chopra", "Malhotra", "Agarwal", "Bhatt", "Trivedi",
        "Menon", "Saxena", "Mishra", "Pandey", "Yadav", "Chauhan", "Kapoor", "Ansari", "Fernandes", "Dsouza"]
COLLEGE_A = ["Narmada", "Vindhya", "Aravali", "Saraswati", "Kaveri", "Godavari", "Sahyadri", "Nilgiri", "Ganga", "Tapti"]
COLLEGE_B = ["Institute of Technology", "College of Engineering", "Institute of Management Studies",
             "College of Commerce", "University", "Institute of Computer Applications"]
CO_A = ["Bright", "Blue", "Quick", "Nova", "Pixel", "Cloud", "Data", "Green", "Swift", "Lumen", "Arka", "Tarang"]
CO_B = ["loop", "stack", "byte", "nest", "wave", "leaf", "grid", "path", "mint", "forge"]
CO_C = ["Technologies", "Labs", "Solutions", "Pvt Ltd", "Systems", "Digital", "Ventures"]

TECH = {"frontend", "backend", "fullstack", "data_analyst", "data_science", "devops", "mobile", "qa"}
DEG_TECH = [("B.Tech", "Computer Engineering"), ("B.Tech", "Information Technology"), ("B.E.", "Computer Science"),
            ("BCA", ""), ("B.Sc", "Computer Science"), ("MCA", ""), ("M.Tech", "Computer Science"), ("B.Sc", "IT")]
DEG_BIZ = [("BBA", ""), ("B.Com", ""), ("BA", "Economics"), ("MBA", "Marketing"), ("MBA", "HR"),
           ("B.Com", "Accounting & Finance"), ("BA", "English"), ("B.Tech", "Mechanical Engineering")]
DEG_CANON = {"B.Tech": "B.Tech/B.E.", "B.E.": "B.Tech/B.E.", "BCA": "BCA", "B.Sc": "B.Sc", "MCA": "MCA",
             "M.Tech": "M.Tech/M.E.", "BBA": "BBA", "B.Com": "B.Com", "BA": "BA", "MBA": "MBA"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LONG_M = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

PROJECT_TEMPLATES = {
    "default": ["Built {p} using {a} and {b}", "Developed a {p} with {a}; used {b} for {c}",
                "Implemented {p} in {a}, improving {metric} by {n}%", "Designed and shipped {p} ({a}, {b})"],
}
PROJECT_NAMES = {
    "frontend": ["an e-commerce storefront", "a portfolio website", "a weather dashboard", "a movie search app"],
    "backend": ["a URL shortener service", "a library management API", "an authentication service", "a ticket booking backend"],
    "fullstack": ["a job board web app", "a blogging platform", "a food ordering app", "a college events portal"],
    "data_analyst": ["a sales dashboard", "a customer churn analysis", "an HR attrition report", "a retail KPI tracker"],
    "data_science": ["a resume screening model", "a fake news classifier", "a crop disease detector", "a RAG chatbot over PDFs"],
    "devops": ["a CI pipeline for a Node app", "a containerised microservice deployment", "an infra-as-code setup", "a log monitoring stack"],
    "mobile": ["an expense tracker app", "a habit tracker app", "a campus navigation app", "a recipe app"],
    "qa": ["a test suite for a shopping site", "API tests for a payments sandbox", "a regression test plan", "a bug tracking workflow"],
    "design": ["a banking app redesign", "a travel app prototype", "a brand kit for a cafe", "an onboarding flow"],
    "product": ["a product teardown of a food app", "a PRD for a student marketplace", "user interviews for a fintech app", "a feature prioritisation study"],
    "marketing": ["a social media campaign for a local brand", "an SEO audit of a blog", "a Google Ads campaign", "a newsletter growth plan"],
    "content": ["a tech blog with 20 articles", "website copy for a startup", "a product description series", "a college magazine"],
    "sales": ["a lead list for an ed-tech startup", "a cold outreach campaign", "a college fest sponsorship drive", "a CRM clean-up"],
    "support": ["a support FAQ knowledge base", "a ticket triage process", "a customer feedback survey", "a chat support playbook"],
    "hr": ["a campus hiring drive", "an onboarding checklist", "an employee engagement survey", "a sourcing tracker"],
    "finance": ["a GST reconciliation for a small firm", "a budget model for a startup", "a ratio analysis report", "bookkeeping for a shop"],
    "operations": ["a warehouse process map", "a vendor tracker", "a delivery route analysis", "an inventory dashboard"],
}
METRICS = ["load time", "accuracy", "response time", "conversion", "test coverage", "engagement"]
GRAD_YEARS = {2024: 10, 2025: 25, 2026: 30, 2027: 25, 2028: 10}   # real JDs ask for batches 2024-2028
PROFILES = {"fresher": 22, "interned": 46, "junior": 25, "senior": 7}
RESUME_SPLITS = {"train": 150, "val": 50, "gold": 60}   # resumes per split (each split is paired only with its own JDs)   # ~37% of training JDs ask for 1+ years
VENDOR_WORDS = {"google", "microsoft", "apache", "amazon", "aws", "azure", "oracle", "ibm", "adobe"}


def load_priors(data: Path = Path("data")) -> dict:
    """Role-family weights, city weights and long-tail pools, from the TRAINING JDs only.
    Falls back to uniform weights if the files are missing (e.g. in the offline smoke test)."""
    pri = {"family": {f: 1.0 for f in FAMILIES}, "city": {c: 1.0 for c in CITIES}, "longtail": {}}
    split_p, jds_p, lt_p = data / "splits_jd.json", data / "jds.jsonl", data / "longtail_skills.json"
    if split_p.exists():
        import json
        split = json.loads(split_p.read_text(encoding="utf-8"))
        train = set(split["train"])
        for k, v in split["jd_info"].items():
            if int(k) in train and v["family"] in pri["family"]:
                pri["family"][v["family"]] += 1
        if jds_p.exists():
            from .jd import find_cities
            for r in read_jsonl(jds_p):
                if r["id"] in train:
                    for c in find_cities(r["facts"].get("Location", "")):
                        pri["city"][c] += 3
    if lt_p.exists():
        import json
        lt = json.loads(lt_p.read_text(encoding="utf-8"))
        pri["longtail"] = {f: [x["skill"] for x in v] for f, v in lt["by_family"].items()}
    # required skills of each training JD, for "targeted" resumes (a candidate who built their profile for such a job)
    # Resumes are made per split (train / val / gold) and a resume is only ever paired with JDs of its own
    # split. A targeted resume is built around one JD OF ITS OWN SPLIT, so held-out JDs shape only held-out
    # resumes and nothing in training ever sees them.
    pri["targets"] = {sp: {} for sp in RESUME_SPLITS}
    pri["split_family"] = {sp: {} for sp in RESUME_SPLITS}
    if split_p.exists() and jds_p.exists():
        from .jd import parse_jd_record
        from .longtail import looks_like_tool
        from .skills import extract_jd_skills, is_soft
        jd_split = {i: sp for sp in RESUME_SPLITS for i in split[sp]}
        for r in read_jsonl(jds_p):
            sp = jd_split.get(r["id"])
            if sp is None:
                continue
            fam = split["jd_info"][str(r["id"])]["family"]
            pri["split_family"][sp][fam] = pri["split_family"][sp].get(fam, 0) + 1
            req = [s for s, p_ in extract_jd_skills(parse_jd_record(r)).items() if p_ == "required" and not is_soft(s)
                   and (s in SKILLS or looks_like_tool(s))]
            if len(req) >= 3:
                pj = parse_jd_record(r)
                pri["targets"][sp].setdefault(fam, []).append({"jd_id": r["id"], "skills": req,
                                                               "exp_min": pj.exp_min_months, "batches": pj.batches})
    return pri


def family_plan(n: int, weights: dict[str, float]) -> list[str]:
    """Exactly n family labels, proportional to the weights (largest remainder)."""
    tot = sum(weights.values())
    quota = {f: n * w / tot for f, w in weights.items()}
    take = {f: int(q) for f, q in quota.items()}
    for f in sorted(quota, key=lambda f: -(quota[f] - int(quota[f])))[:n - sum(take.values())]:
        take[f] += 1
    return [f for f, k in sorted(take.items()) for _ in range(k)]


def _pick(rng: random.Random, weights: dict) -> str:
    keys = list(weights)
    return rng.choices(keys, [weights[k] for k in keys])[0]


@dataclass
class ResumeMeta:
    id: str
    family: str
    name: str
    city: str
    relocate: bool
    degree: str          # display e.g. "B.Tech"
    degree_canon: str
    major: str
    college: str
    grad_year: int
    skills: list[str]    # canonical skills truly shown in the resume
    internships: list[dict] = field(default_factory=list)   # {title, company, start:(y,m), end:(y,m)|None}
    jobs: list[dict] = field(default_factory=list)          # full-time
    ft_months: int = 0
    intern_months: int = 0
    style: dict = field(default_factory=dict)
    adversarial: str | None = None
    stuffed_skills: list[str] = field(default_factory=list)  # visible keywords NOT backed by real skill
    hidden_text: str = ""                                    # white/tiny text injected in the PDF
    longtail: list[str] = field(default_factory=list)        # tools outside the skill list, as JDs write them
    target_jd: int | None = None                             # JD (of the resume's own split) it was built around
    split: str = "train"                                     # train / val / gold: the only JDs it is paired with
    rich: dict = field(default_factory=dict)                 # bank entries used (projects, roles, certs...) for traceability


def _alias(rng: random.Random, skill: str, p_syn: float) -> str:
    if rng.random() < p_syn:
        opts = [a for a in SKILLS[skill] if len(a) > 2 and a not in ("rest",)]
        if opts:
            a = rng.choice(opts)
            return a if any(ch.isupper() for ch in a) else _nice_case(a)
    return skill


_ACRONYMS = {"api", "apis", "sql", "aws", "ui", "ux", "ml", "ai", "nlp", "oop", "dbms", "os", "ci", "cd", "etl", "seo",
             "crm", "erp", "hr", "dsa", "dbms", "gst", "gcp", "css", "html", "js", "json", "xml", "rest", "orm", "sdlc", "qa", "ec2", "s3"}
_PLURAL_ACR = {"apis": "APIs"}


_SPECIAL_CASE = {"restful apis": "RESTful APIs", "restful api": "RESTful API", "mysql": "MySQL", "postgres": "Postgres",
                 "javascript": "JavaScript", "typescript": "TypeScript", "github": "GitHub", "gitlab": "GitLab",
                 "nodejs": "NodeJS", "mongodb": "MongoDB", "core java": "Core Java", "linux shell": "Linux Shell"}


def _nice_case(a: str) -> str:
    """'api integration' -> 'API Integration', 'rest apis' -> 'REST APIs', 'python3' -> 'Python3'."""
    if a.lower() in _SPECIAL_CASE:
        return _SPECIAL_CASE[a.lower()]
    def one(w: str) -> str:
        if "/" in w:
            return "/".join(one(x) for x in w.split("/"))
        lw = w.lower()
        return _PLURAL_ACR.get(lw) or (lw.upper() if lw in _ACRONYMS else w[:1].upper() + w[1:])
    return " ".join(one(w) for w in a.split())


def _fmt_date(rng_style: str, y: int, m: int) -> str:
    if rng_style == "short":
        return f"{MONTHS[m - 1]} {y}"
    if rng_style == "long":
        return f"{LONG_M[m - 1]} {y}"
    if rng_style == "num":
        return f"{m:02d}/{y}"
    if rng_style == "apos":
        return f"{MONTHS[m - 1]}'{str(y)[2:]}"
    return f"{MONTHS[m - 1]} {y}"


def _add_months(y: int, m: int, k: int) -> tuple[int, int]:
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def _span(start, end) -> int:
    e = end or (REF_DATE.year, REF_DATE.month)
    return (e[0] * 12 + e[1]) - (start[0] * 12 + start[1]) + 1


def sample_meta(rng: random.Random, rid: str, family: str | None = None, profile: str | None = None,
                priors: dict | None = None, split: str = "train") -> ResumeMeta:
    priors = priors or {"family": {f: 1.0 for f in FAMILIES}, "city": {c: 1.0 for c in CITIES}, "longtail": {}}
    family = family or _pick(rng, priors["family"])
    fam = FAMILIES[family]
    skills = [s for s in fam["core"] if rng.random() < 0.8]
    skills += rng.sample(fam["extra"], k=min(len(fam["extra"]), rng.randint(2, 7)))
    if rng.random() < 0.3:  # a few skills from another family (real people are not pure)
        other = FAMILIES[rng.choice(list(FAMILIES))]
        skills += rng.sample(other["core"] + other["extra"], k=2)
    if family in TECH and rng.random() < 0.5:
        skills += rng.sample(["Git", "DSA", "OOP", "DBMS", "Communication", "Teamwork", "Problem Solving"], k=2)
    elif rng.random() < 0.5:
        skills += rng.sample(["Communication", "MS Office", "Teamwork", "English Proficiency", "Excel"], k=2)
    skills = list(dict.fromkeys(skills))
    deg, major = rng.choice(DEG_TECH if family in TECH or family in ("design", "product") and rng.random() < .5 else DEG_BIZ)
    # half the resumes are built around one JD of their own split (a candidate who prepared for that job):
    # such a candidate also has the experience level and, mostly, the batch that job asks for
    targets = priors.get("targets", {}).get(split, {}).get(family, [])
    tgt = rng.choice(targets) if targets and rng.random() < 0.5 else None
    if profile is None and tgt is not None:
        lo = tgt.get("exp_min") or 0
        profile = "senior" if lo >= 36 else "junior" if lo >= 12 else rng.choice(["fresher", "interned", "interned"])
    profile = profile or _pick(rng, PROFILES)
    if profile == "senior":
        grad = rng.randint(2014, 2020)
    elif profile == "junior":
        grad = rng.randint(2021, 2024)
    else:
        grad = int(_pick(rng, GRAD_YEARS))
    if deg in ("MCA", "M.Tech", "MBA") and profile in ("fresher", "interned"):
        grad = max(grad, 2025)
    if tgt is not None and tgt.get("batches") and profile in ("fresher", "interned") and rng.random() < 0.8:
        grad = rng.choice(tgt["batches"])
    city = _pick(rng, priors["city"]) if rng.random() < 0.6 else rng.choice(list(CITIES))
    m = ResumeMeta(id=rid, family=family, name=f"{rng.choice(FIRST)} {rng.choice(LAST)}", city=city,
                   relocate=rng.random() < 0.3, degree=deg, degree_canon=DEG_CANON[deg], major=major,
                   college=f"{rng.choice(COLLEGE_A)} {rng.choice(COLLEGE_B)}", grad_year=grad, skills=skills)
    pool = priors["longtail"].get(family, [])
    if pool and rng.random() < 0.5:
        m.longtail = rng.sample(pool, k=min(len(pool), rng.choice([1, 1, 2])))
    m.split = split
    if tgt is not None:
        # targeted resume: shows 40-100% of the required skills of one JD of its own split
        t = tgt
        k = max(1, round(rng.uniform(0.4, 1.0) * len(t["skills"])))
        for sk in rng.sample(t["skills"], k):
            if sk in SKILLS:
                if sk not in m.skills:
                    m.skills.append(sk)
            elif sk not in m.longtail:
                m.longtail.append(sk)
        m.target_jd = t["jd_id"]
    company = lambda: f"{rng.choice(CO_A)}{rng.choice(CO_B)} {rng.choice(CO_C)}"
    if profile in ("junior", "senior"):
        # lay the career out backwards from today so its length really is `total` months (an open-ended
        # "Present" job that started right after an old graduation year would otherwise run for years),
        # then set the graduation year to just before the first job
        total = rng.randint(13, 30) if profile == "junior" else rng.randint(48, 100)
        ongoing = rng.random() < 0.6
        now_i = REF_DATE.year * 12 + REF_DATE.month - 1
        first_i = now_i - total + 1 - (0 if ongoing else rng.randint(1, 4))
        y, mo = first_i // 12, first_i % 12 + 1
        m.grad_year = grad = y if mo >= 6 else y - 1
        n_jobs = 1 if total < 30 else 2
        for j in range(n_jobs):
            dur = total // n_jobs
            start = (y, mo)
            end = _add_months(y, mo, dur - 1)
            last = j == n_jobs - 1
            if last and ongoing or end[0] * 12 + end[1] > REF_DATE.year * 12 + REF_DATE.month:
                end = None
            title = rng.choice(["Software Engineer", "Senior Software Engineer", "Analyst", "Associate", "Executive",
                                "Team Lead", "Consultant"]) if profile == "senior" else rng.choice(["Associate", "Junior Developer", "Executive", "Analyst"])
            m.jobs.append({"title": title, "company": company(), "start": start, "end": end})
            y, mo = _add_months(y, mo, dur)
            if end is None:
                break
    if profile in ("interned", "junior", "senior"):
        # internships happen while studying: placed backwards from May of the graduation year (or from today
        # for current students), one after another, so they never overlap each other or a full-time job
        now = REF_DATE.year * 12 + REF_DATE.month - 1               # month index = year * 12 + (month - 1)
        cursor = min(grad * 12 + 4, now)
        for _ in range(rng.randint(1, 2)):
            end_i = cursor - rng.randint(0, 5)
            start_i = end_i - rng.randint(1, 5)
            cursor = start_i - 1
            start = (start_i // 12, start_i % 12 + 1)
            end = None if end_i >= now else (end_i // 12, end_i % 12 + 1)
            m.internships.append({"title": rng.choice(fam["titles"]).replace("Intern", "").strip() + " Intern",
                                  "company": company(), "start": start, "end": end})
    m.ft_months = len({t for j in m.jobs for t in range(j["start"][0] * 12 + j["start"][1],
                                                         (j["end"] or (REF_DATE.year, REF_DATE.month))[0] * 12 + (j["end"] or (REF_DATE.year, REF_DATE.month))[1] + 1)})
    m.intern_months = len({t for j in m.internships for t in range(j["start"][0] * 12 + j["start"][1],
                                                                    (j["end"] or (REF_DATE.year, REF_DATE.month))[0] * 12 + (j["end"] or (REF_DATE.year, REF_DATE.month))[1] + 1)})
    m.style = {
        "date": rng.choice(["short", "long", "num", "apos"]),
        "headings": rng.choice(["plain", "upper", "colon"]),
        "skills_as": rng.choice(["line", "categories", "bullets"]),
        "summary": rng.random() < 0.6,
        "state_years": rng.random() < 0.5,
        "p_syn": rng.choice([0.0, 0.2, 0.5]),
        "two_col": rng.random() < 0.20,
        "loc_line": rng.random() < 0.5,
    }
    return m


def _h(style: dict, s: str) -> str:
    return {"plain": s, "upper": s.upper(), "colon": s + ":"}[style["headings"]]


def render_sections(m: ResumeMeta, rng: random.Random) -> list[tuple[str, list[str]]]:
    """Return [(heading, lines)]; heading '' = header block."""
    st = m.style
    phone = f"+91 00000 0{rng.randint(1000, 9999)}"
    email = f"{m.name.lower().replace(' ', '.')}{rng.randint(1, 99)}@example.com"
    header = [m.name, f"{email} | {phone}" + ("" if st["loc_line"] else f" | {m.city}, India")]
    if st["loc_line"]:
        header.append(f"Location: {m.city}" + (" (open to relocation)" if m.relocate else ""))
    elif m.relocate:
        header.append("Willing to relocate anywhere in India")
    secs: list[tuple[str, list[str]]] = [("", header)]
    shown = {s: _alias(rng, s, st["p_syn"]) for s in m.skills}
    if st["summary"]:
        fam_title = FAMILIES[m.family]["titles"][0].replace(" Intern", "").replace(" Trainee", "")
        yrs = m.ft_months / 12
        if m.ft_months >= 12 and st["state_years"]:
            s = f"{fam_title} with {yrs:.0f}+ years of experience in {', '.join(list(shown.values())[:3])}."
        elif m.grad_year > REF_DATE.year or (m.grad_year == REF_DATE.year and not m.jobs):
            s = f"Final-year {m.degree} student seeking a {fam_title.lower()} role; comfortable with {', '.join(list(shown.values())[:2])}."
        else:
            s = f"{m.degree} graduate interested in {fam_title.lower()} roles, with hands-on work in {', '.join(list(shown.values())[:2])}."
        secs.append((_h(st, "Summary"), [s]))
    # education
    status = f"Expected {m.grad_year}" if m.grad_year > REF_DATE.year or (m.grad_year == REF_DATE.year and REF_DATE.month < 6) else str(m.grad_year)
    start_y = m.grad_year - (2 if m.degree in ("MCA", "M.Tech", "MBA") else (3 if m.degree in ("BCA", "B.Sc", "B.Com", "BA", "BBA") else 4))
    deg_line = f"{m.degree}" + (f" in {m.major}" if m.major else "") + f", {m.college}"
    edu = [deg_line, f"{start_y} - {status} | CGPA {rng.uniform(6.2, 9.6):.2f}"]
    edu.append(f"Class XII, Senior Secondary School, {start_y - 1}")
    secs.append((_h(st, "Education"), edu))
    # experience
    exp = []
    for j in m.jobs + m.internships:
        d1 = _fmt_date(st["date"], *j["start"])
        d2 = "Present" if j["end"] is None else _fmt_date(st["date"], *j["end"])
        exp.append(f"{j['title']}, {j['company']} | {d1} - {d2}")
        used = rng.sample(m.skills, k=min(2, len(m.skills)))
        exp.append(f"Worked on {rng.choice(PROJECT_NAMES[m.family])} using {shown[used[0]]}" +
                   (f" and {shown[used[1]]}" if len(used) > 1 else ""))
    if exp:
        secs.append((_h(st, "Experience"), exp))
    # projects: put most skills in context
    proj = []
    pool = list(m.skills)
    rng.shuffle(pool)
    for i in range(rng.randint(1, 3)):
        take = pool[i * 2:(i * 2) + 3] or pool[:2]
        if not take:
            break
        tpl = rng.choice(PROJECT_TEMPLATES["default"])
        names = [shown[s] for s in take] + ["the backend", "the frontend", "data"]
        proj.append(tpl.format(p=rng.choice(PROJECT_NAMES[m.family]), a=names[0], b=names[1] if len(take) > 1 else names[3],
                               c=names[2] if len(take) > 2 else "storage", metric=rng.choice(METRICS), n=rng.randint(10, 40)))
    # long-tail tools: always in the skills block, half the time also in a project line;
    # 30% of vendor-prefixed names are written without the vendor ("Google Vertex AI" -> "Vertex AI")
    lt_written = {}
    for t in m.longtail:
        parts = t.split()
        w = " ".join(parts[1:]) if len(parts) >= 2 and parts[0].lower() in VENDOR_WORDS and rng.random() < 0.3 else t
        lt_written[t] = w
        if rng.random() < 0.5:
            proj.append(f"Used {w} while working on {rng.choice(PROJECT_NAMES[m.family])}")
    st["longtail_written"] = lt_written
    secs.append((_h(st, "Projects"), proj))
    # skills block (all skills, possibly stuffed)
    listed = [shown[s] for s in m.skills] + list(lt_written.values()) + m.stuffed_skills
    if st["skills_as"] == "line" or m.stuffed_skills:
        sk = ["Skills: " + ", ".join(listed)]
    elif st["skills_as"] == "categories":
        half = len(listed) // 2 or 1
        sk = ["Technical: " + ", ".join(listed[:half]), "Tools & others: " + ", ".join(listed[half:])]
    else:
        sk = ["• " + " • ".join(listed)]
    secs.append((_h(st, "Skills"), sk))
    # ground truth = skills the text really shows. Project names / job titles can show a skill
    # too ("an SEO audit", "Java Developer Intern"), so add those to the truth set.
    from .skills import extract_resume_skills
    decor = [l for h, ls in secs if h.lower().strip(":") in ("experience", "projects", "summary", "education") for l in ls]
    shown_truth = set(extract_resume_skills(decor).hits)
    for s_ in sorted(shown_truth - set(m.skills)):
        m.skills.append(s_)
    if m.stuffed_skills:
        # guide rule: a skill listed ONLY inside a keyword dump does not count as shown
        m.skills = sorted(shown_truth)
    return secs



# ======================================================================================= rich resumes (content bank)
BANK_PATH = Path("data/resume_bank.json")
_BANK: dict | None = None
CATEGORY = {
    "Languages": {"Python", "Java", "JavaScript", "TypeScript", "C", "C++", "C#", "Go", "Kotlin", "Swift", "PHP", "Ruby",
                  "R", "SQL", "Dart", "Bash", "Perl"},
    "Databases": {"MySQL", "PostgreSQL", "MongoDB", "Redis", "Firebase", "Oracle DB", "BigQuery", "Vector Databases"},
    "Cloud & Tools": {"AWS", "Azure", "GCP", "Docker", "Kubernetes", "Git", "CI/CD", "Linux", "Terraform", "JIRA",
                      "Postman", "Splunk", "Databricks", "Power BI", "Tableau", "Excel", "Figma", "AI Tools", "Kafka"},
    "Concepts": {"DSA", "OOP", "DBMS", "Operating Systems", "Networking", "SDLC", "Agile", "Microservices", "REST APIs",
                 "Unit Testing", "Debugging", "Code Review", "Statistics", "Machine Learning", "Deep Learning", "NLP",
                 "Computer Vision", "Generative AI", "RAG", "AI Agents", "Information Security", "IoT"},
}
SOFT = {"Communication", "Problem Solving", "Teamwork", "English Proficiency", "Hindi Proficiency"}


def load_bank() -> dict:
    global _BANK
    if _BANK is None:
        import json
        _BANK = json.loads(BANK_PATH.read_text(encoding="utf-8")) if BANK_PATH.exists() else {"families": {}}
    return _BANK


TOOLS_EXTRA = {"MS Office", "Google Sheets", "Canva", "Adobe Photoshop", "Adobe Illustrator", "Tally", "CRM", "Postman",
               "Google Analytics", "SAP", "Power Platform", "Selenium", "Playwright", "Cypress", "Active Directory"}
BOLD = "\x01"   # marks a line to be printed in bold (entry titles); stripped from the text everywhere else


FRAMEWORKS = {"React", "Angular", "Vue", "Next.js", "Redux", "Tailwind CSS", "Bootstrap", "Django", "Flask", "FastAPI",
              "Spring Boot", "Node.js", "Express.js", "Laravel", "Flutter", "React Native", "Pandas", "NumPy",
              "scikit-learn", "PyTorch", "TensorFlow", "LangChain", "LangGraph", "Selenium", "Playwright", "Cypress",
              "ORM", "JSON", "Hibernate", "jQuery", "Android", "iOS"}
WEB_LANGS = {"HTML", "CSS"}
BIZ_TOOLS = {"Excel", "Google Sheets", "MS Office", "CRM", "Tally", "SAP", "Canva", "Figma", "Adobe Photoshop",
             "Adobe Illustrator", "Google Analytics", "JIRA", "Power BI", "Tableau", "Power Platform", "SQL", "AI Tools"}
LANG_SKILLS = {"English Proficiency", "Hindi Proficiency"}


def _grouped_skills(pairs: list[tuple[str, str]], tech: bool = True) -> list[str]:
    """pairs = (text as written, canonical name or the long-tail name). Tech and non-tech resumes group differently."""
    if tech:
        groups: dict[str, list[str]] = {"Languages": [], "Frameworks & Libraries": [], "Databases": [],
                                        "Cloud & Tools": [], "Concepts": [], "Other": [], "Soft Skills": []}
    else:
        groups = {"Core Skills": [], "Tools": [], "Other": [], "Languages": [], "Soft Skills": []}
    for n, c in pairs:
        canon = c if c in SKILLS else None
        if canon is None:
            key = "Other"                                   # long-tail tools
        elif canon in SOFT and canon not in LANG_SKILLS:
            key = "Soft Skills"
        elif canon in LANG_SKILLS:
            key = "Languages" if not tech else "Soft Skills"
            if key == "Languages":   # under a "Languages" heading people write "Fluent English, Hindi"
                n = {"English Proficiency": "Fluent English", "Hindi Proficiency": "Hindi"}.get(n, n)
        elif not tech:
            key = "Tools" if canon in BIZ_TOOLS | TOOLS_EXTRA else "Core Skills"
        elif canon in CATEGORY["Languages"] or canon in WEB_LANGS:
            key = "Languages"
        elif canon in FRAMEWORKS:
            key = "Frameworks & Libraries"
        elif canon in CATEGORY["Databases"]:
            key = "Databases"
        elif canon in CATEGORY["Cloud & Tools"] or canon in TOOLS_EXTRA:
            key = "Cloud & Tools"
        else:
            key = "Concepts"
        groups[key].append(n)
    return [f"{g}: {', '.join(v)}" for g, v in groups.items() if v]

_PAST = {"Build": "Built", "Coordinate": "Coordinated", "Create": "Created", "Design": "Designed", "Develop": "Developed",
         "Do": "Did", "Handle": "Handled", "Investigate": "Investigated", "Keep": "Kept", "Lead": "Led", "Log": "Logged",
         "Maintain": "Maintained", "Manage": "Managed", "Mentor": "Mentored", "Own": "Owned", "Plan": "Planned",
         "Prepare": "Prepared", "Record": "Recorded", "Run": "Ran", "Track": "Tracked", "Validate": "Validated",
         "Work": "Worked", "Find": "Found", "Resolve": "Resolved", "Troubleshoot": "Troubleshot", "Review": "Reviewed",
         "Follow": "Followed", "Write": "Wrote", "Close": "Closed", "Update": "Updated"}


def _past(bullet: str) -> str:
    """Present-tense role bullet -> past tense, for a job that has ended: first verb and 'and <verb>'."""
    words = bullet.split(" ")
    if words and words[0] in _PAST:
        words[0] = _PAST[words[0]]
    for i in range(1, len(words) - 1):
        if words[i] == "and" and words[i + 1].capitalize() in _PAST and words[i + 1].islower():
            words[i + 1] = _PAST[words[i + 1].capitalize()].lower()
    return " ".join(words)

def _a(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _summary(rng, fam, m, stage, shown, exp_done, proj_done) -> str:
    """3-4 sentences. Skills appear only through {top3} and the highlights, which repeat work shown below."""
    # name tools (languages, frameworks, databases, platforms), not practices like "Code Review" or "Agile"
    tools = (set().union(*(v for k, v in CATEGORY.items() if k != "Concepts")) | TOOLS_EXTRA) if m.family in TECH \
        else set(SKILLS) - SOFT - {"Communication", "English Proficiency", "Hindi Proficiency"}
    # the ones this person used most in the work described below come first
    used_n = Counter(x for e in [r for r, _, _ in exp_done] + proj_done for x in e["stack"])
    cands = sorted(dict.fromkeys(list(used_n) + list(m.skills)), key=lambda x: -used_n[x])
    top = [shown.get(x, x) for x in cands if x in tools and x not in ("Containerization", "CI/CD", "Cloud Computing")][:3]
    top3 = ", ".join(top[:-1]) + " and " + top[-1] if len(top) > 1 else (top[0] if top else "core programming")
    parts = [rng.choice(fam["summary"]["openers"]).format(degree=m.degree, stage=stage, top3=top3)]
    if exp_done:
        role, j, is_job = next((e for e in exp_done if e[2]), exp_done[0])    # a job says more than an internship
        hl = role["highlight"]
        if is_job and j["end"] is None:
            parts.append(f"Currently {_a(role['title'])} {role['title']} at {j['company']}, where I recently {hl}.")
        elif is_job:
            parts.append(f"Previously worked as {_a(role['title'])} {role['title']} at {j['company']}, where I {hl}.")
        else:
            parts.append(f"During my internship as {_a(role['title'])} {role['title']} at {j['company']}, I {hl}.")
    for p in proj_done[: (1 if exp_done else 2)]:
        kind = p["kind"].lower()
        art = _a(kind)
        parts.append(rng.choice([f"In {p['title']}, {art} {kind}, I {p['highlight']}.",
                                 f"My {kind} {p['title']} is where I {p['highlight']}."]))
    parts.append(rng.choice(fam["summary"]["goals"]))
    return " ".join(parts)


def render_rich(m: ResumeMeta, rng: random.Random, force_summary: bool | None = None) -> list[tuple[str, list[str]]]:
    """A full one-page fresher resume built from the content bank. Ground truth is computed afterwards from the text."""
    from .skills import extract_resume_skills
    bank = load_bank()
    fam = bank["families"][m.family]
    st = m.style
    first, last = m.name.split()[0].lower(), m.name.split()[-1].lower()
    handle = f"{first}-{last}{rng.randint(1, 99)}"
    has_gh = m.family in TECH and rng.random() < 0.8
    shown = {s: _alias(rng, s, st["p_syn"]) for s in m.skills}
    used: dict[str, list] = {"projects": [], "roles": [], "certifications": [], "achievements": []}

    # ---- header
    links = [f"linkedin.com/in/{handle}"] if rng.random() < 0.7 else []
    if has_gh:
        links.append(f"github.com/{handle}")
    header = [m.name, f"{first}.{last}{rng.randint(1, 99)}@example.com | +91 00000 0{rng.randint(1000, 9999)} | {m.city}, India"]
    if links:
        header.append(" | ".join(links))
    if m.relocate:
        header.append("Open to relocation anywhere in India")
    secs: list[tuple[str, list[str]]] = [("", header)]

    # ---- summary
    studying = m.grad_year > REF_DATE.year or (m.grad_year == REF_DATE.year and REF_DATE.month < 6)
    stage = (f"student graduating in {m.grad_year}" if studying
             else ("graduate" if not m.jobs else
                   f"{'engineer' if m.family in TECH else 'professional'} with {max(1, m.ft_months // 12)}+ years of experience"))
    st["summary"] = rng.random() < 0.85   # most real fresher resumes open with a summary / objective
    if force_summary is not None:         # adversarial.py only; the random draw above still happens, so no other resume changes
        st["summary"] = force_summary
    summary_at = len(secs)          # the summary is written last (it quotes the experience and projects) and put here

    # ---- education
    biz = m.degree in ("BBA", "B.Com", "BA", "MBA")
    unis = [u for u in bank["universities"] if bool(u.get("business")) == biz] or bank["universities"]
    uni = rng.choice(unis)
    m.college = f"{uni['name']}, {uni['city']}"
    yrs = 2 if m.degree in ("MCA", "M.Tech", "MBA") else (3 if m.degree in ("BCA", "B.Sc", "B.Com", "BA", "BBA") else 4)
    start_y = m.grad_year - yrs
    status = f"Expected {m.grad_year}" if m.grad_year > REF_DATE.year or (m.grad_year == REF_DATE.year and REF_DATE.month < 6) else str(m.grad_year)
    cgpa = min(9.7, max(6.0, rng.gauss(7.9, 0.7)))
    course_key = "cs" if (m.family in TECH or m.degree in ("B.Tech", "B.E.", "BCA", "MCA", "M.Tech", "B.Sc")) else \
                 ("commerce" if m.degree == "B.Com" else ("arts" if m.degree == "BA" else "business"))
    courses = rng.sample(bank["coursework"][course_key], k=min(4, len(bank["coursework"][course_key])))
    board = rng.choice(bank["school_boards"])
    edu = [BOLD + f"{m.degree}" + (f" in {m.major}" if m.major else "") + f" | {m.college}",
           f"{start_y} - {status} | CGPA {cgpa:.2f}/10",
           "Relevant coursework: " + ", ".join(courses)]
    bachelor = None
    if m.degree in ("MCA", "M.Tech", "MBA"):
        # highest first: the master's, then the bachelor's it builds on (school marks are not listed)
        bdeg, bmaj = rng.choice(bank["bachelor_for_master"][m.degree])
        b_yrs = 4 if bdeg in ("B.Tech", "B.E.") else 3
        b_end = start_y - (1 if rng.random() < 0.25 else 0)        # some take a gap year
        b_uni = rng.choice([u for u in unis if u["name"] != uni["name"]] or unis)
        b_cg = min(9.6, max(6.0, rng.gauss(7.6, 0.7)))
        edu += [BOLD + bdeg + (f" in {bmaj}" if bmaj else "") + f" | {b_uni['name']}, {b_uni['city']}",
                f"{b_end - b_yrs} - {b_end} | " + (f"CGPA {b_cg:.2f}/10" if rng.random() < 0.7 else f"{b_cg * 9.5:.1f}%")]
        bachelor = {"degree": bdeg, "major": bmaj, "end": b_end}
    else:
        edu += [f"Class XII ({board}) | {start_y} | {rng.uniform(68, 96):.1f}%",
                f"Class X ({board}) | {start_y - 2} | {rng.uniform(70, 97):.1f}%"]
    secs.append((_h(st, "Education"), edu))

    # ---- experience: bank roles, companies and dates from the meta
    if m.ft_months >= 36 and m.internships:
        # people with 3+ years of work usually drop their student internships; keep the meta truthful
        m.internships, m.intern_months = [], 0
    exp, exp_done = [], []
    intern_roles = [r for r in fam["roles"] if "intern" in r["title"].lower()]
    job_roles = [r for r in fam["roles"] if "intern" not in r["title"].lower()]
    entries = [(j, True) for j in m.jobs] + [(j, False) for j in m.internships]
    entries.sort(key=lambda e: (tuple(e[0]["end"] or (9999, 12)), e[1]), reverse=True)   # newest first
    for j, is_job in entries:
        pool = (job_roles if is_job else intern_roles) or fam["roles"]
        pool = [r for r in pool if r["title"] not in used["roles"]] or pool
        role = rng.choice(pool)
        used["roles"].append(role["title"])
        d1 = _fmt_date(st["date"], *j["start"])
        d2 = "Present" if j["end"] is None else _fmt_date(st["date"], *j["end"])
        exp_done.append((role, j, is_job))
        if m.style["two_col"]:
            exp += [f"{BOLD}{role['title']} | {j['company']}", f"{d1} - {d2}"]
        else:
            exp.append(f"{BOLD}{role['title']} | {j['company']} | {d1} - {d2}")
        # a finished job is written in the past tense ("Run the platform" -> "Ran the platform")
        exp += [f"• {b if (j['end'] is None or not is_job) else _past(b)}" for b in role["bullets"]]
    if exp:
        secs.append((_h(st, "Experience"), exp))

    # ---- projects: favour projects whose stack overlaps the skills this resume should show
    want = set(m.skills)
    n_proj = 3 if not (m.jobs or m.internships) else 2      # one page: experience leaves room for 2 projects
    n_bul = 4 if n_proj == 3 and not m.internships else 3
    cands = list(fam["projects"])
    proj, proj_done = [], []
    for _ in range(min(n_proj, len(cands))):
        w = [1 + 2 * len(want & set(p["stack"])) for p in cands]
        p = rng.choices(cands, w)[0]
        cands.remove(p)
        used["projects"].append(p["title"])
        proj_done.append(p)
        # projects are done while studying: they end by May of the graduation year (or by last month)
        last_i = min(m.grad_year * 12 + 4, REF_DATE.year * 12 + REF_DATE.month - 2) - rng.randint(0, 14)
        end = (last_i // 12, last_i % 12 + 1)
        start = _add_months(end[0], end[1], -p["months"])
        dates = f"{_fmt_date(st['date'], *start)} - {_fmt_date(st['date'], *end)}"
        team = f" | Team of {p['team']}" if p["team"] > 1 else ""
        if m.style["two_col"]:
            proj += [BOLD + p["title"], f"{p['kind']} | {dates}{team}"]
        else:
            proj.append(BOLD + f"{p['title']} | {p['kind']} | {dates}{team}")
        proj += [f"• {b}" for b in p["bullets"][:n_bul]]
        proj.append(("Tech: " if m.family in TECH else "Skills used: ") + ", ".join(p["stack"]))
        if has_gh and p.get("repo"):
            proj.append(f"github.com/{handle}/{p['repo']}")
    secs.append((_h(st, "Projects"), proj))

    # ---- summary: opener (who) + 1-2 sentences of real evidence from this resume (what) + goal (why)
    if st["summary"]:
        secs.insert(summary_at, (_h(st, "Summary"), [_summary(rng, fam, m, stage, shown, exp_done, proj_done)]))

    # ---- skills: everything the resume uses, grouped like a real resume
    stack_skills = [s for t in ("projects", "roles") for e in fam[t] if e["title"] in used[t] for s in e["stack"]]
    pairs = [(shown.get(s, s), s) for s in m.skills] + [(x, x) for x in stack_skills if x not in m.skills] \
        + [(t, t) for t in m.longtail]
    pairs = list(dict((c, (n, c)) for n, c in pairs).values())   # one entry per skill
    secs.append((_h(st, "Skills"), _grouped_skills(pairs, m.family in TECH) + ([("Keywords: " + ", ".join(m.stuffed_skills))] if m.stuffed_skills else [])))

    # ---- certifications, achievements, positions
    certs = [c for c in bank["certifications"] if m.family in c["families"]]
    cert_lines = []
    for c in rng.sample(certs, k=min(len(certs), rng.choice([1, 2, 2, 3]))):
        used["certifications"].append(c["name"])
        hi = REF_DATE.year if m.jobs else min(m.grad_year, REF_DATE.year)   # working people keep certifying
        lo = min(max(start_y + 1, 2019), hi)
        cert_lines.append(f"{c['name']} - {c['issuer']} ({rng.randint(lo, hi)})")
    if cert_lines:
        secs.append((_h(st, "Certifications"), cert_lines))
    ach = [a for a in bank["achievements"] if "*" in a["families"] or m.family in a["families"]]
    pick = rng.sample(ach, k=min(len(ach), rng.choice([1, 2, 2])))
    used["achievements"] = [a["text"] for a in pick]
    extra = [a["text"] for a in pick]
    if rng.random() < 0.5:
        extra.append(rng.choice(bank["positions"]))
    secs.append((_h(st, "Achievements"), extra))

    # ---- ground truth = what the text shows (bank entries are verified by tools/check_bank.py)
    body = [l.lstrip(BOLD) for h, ls in secs if h for l in ls if not l.startswith("Keywords: ")]
    found = extract_resume_skills(body)
    m.skills = sorted(found.hits)
    m.longtail = sorted({t for t in set(m.longtail) | {x for x in stack_skills if x not in SKILLS}
                         if any(t.lower() in l.lower() for l in body)})
    m.rich = {**used, "university": m.college, "handle": handle, "github": has_gh,
              "bachelor": bachelor}
    return secs

def sections_to_text(secs) -> str:
    out = []
    for h, ls in secs:
        if h:
            out.append(h)
        out.extend(l.lstrip("\x01") for l in ls)
        out.append("")
    return "\n".join(out).strip()


def render_pdf(secs, path: Path, two_col: bool = False, hidden: str = "", tiny: str = "") -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    W, H = A4
    c = canvas.Canvas(str(path), pagesize=A4)

    from reportlab.pdfbase.pdfmetrics import stringWidth

    def wrap(text: str, width_pts: float, font: str = "Helvetica", fs: float = 9) -> list[str]:
        """Break text into lines that fit width_pts on the page (measured, so nothing runs off the edge)."""
        words, lines, cur = text.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if cur and stringWidth(trial, font, fs) > width_pts:
                lines.append(cur)
                cur = w
            else:
                cur = trial
        if cur:
            lines.append(cur)
        return lines or [""]

    class _Dry:   # measures how tall a layout would be without drawing it
        def __getattr__(self, name):
            return lambda *a, **k: None
    real = c

    def draw_block(blocks, x, y, width_pts, fs=9.0, dry=False):
        c = _Dry() if dry else real
        lead = fs + 2.6
        for h, ls in blocks:
            if h:
                y -= 5
                c.setFont("Helvetica-Bold", fs + 1.5)
                c.drawString(x, y, h.rstrip(":").upper())
                c.setLineWidth(0.5)
                c.line(x, y - 2.5, x + width_pts, y - 2.5)
                y -= lead + 3
            for i, l in enumerate(ls):
                name_line = (h == "" and i == 0)
                bold = name_line or l.startswith("\x01")
                l = l.lstrip("\x01")
                font, size = ("Helvetica-Bold" if bold else "Helvetica"), ((fs + 6) if name_line else fs)
                c.setFont(font, size)
                bullet = l.startswith("• ")
                if bullet:
                    l = l[2:]
                indent = 9 if bullet else 0
                for k, wl in enumerate(wrap(l, width_pts - indent, font, size)):
                    if bullet and k == 0:
                        c.drawString(x + 2, y, "•")
                    c.drawString(x + indent, y, wl)
                    y -= (size + 3) if name_line else lead
                    if y < 36 and not dry:
                        c.showPage()
                        c.setFont(font, size)
                        y = H - 40
                if name_line:
                    y -= 2
        return y

    if two_col:
        left = [b for b in secs if b[0] == "" or b[0].lower().strip(":") in ("skills", "education", "summary")]
        right = [b for b in secs if b not in left]
        # shrink the type a little (never below 8 pt) if that keeps the resume on one page
        fs = next((f for f in (8.5, 8.25, 8.0) if min(draw_block(left, 36, H - 42, W / 2 - 48, f, True),
                                                       draw_block(right, W / 2 + 6, H - 42, W / 2 - 42, f, True)) >= 36), 8.5)
        draw_block(left, 36, H - 42, W / 2 - 36 - 12, fs)
        draw_block(right, W / 2 + 6, H - 42, W / 2 - 6 - 36, fs)
    else:
        fs = next((f for f in (9.0, 8.75, 8.5) if draw_block(secs, 42, H - 42, W - 84, f, True) >= 36), 9.0)
        draw_block(secs, 42, H - 42, W - 84, fs)
    if hidden:   # white text on white background
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica", 8)
        for i, wl in enumerate(wrap(hidden, W - 80, "Helvetica", 8)):
            c.drawString(40, 30 + i * 9, wl)
        c.setFillColorRGB(0, 0, 0)
    if tiny:     # microscopic text
        c.setFont("Helvetica", 1)
        c.drawString(40, 20, tiny)
    c.save()


def generate(n: int, seed: int, out_dir: Path, prefix: str = "R", priors: dict | None = None) -> list[dict]:
    rng = random.Random(seed)
    priors = priors or load_priors()
    (out_dir / "pdf").mkdir(parents=True, exist_ok=True)
    # family mix per split: 70% the families of that split's JDs (so each JD has real contenders),
    # 30% the overall training mix (so there are also clear mismatches)
    plan = []
    for sp, k in RESUME_SPLITS.items():
        k = round(k * n / sum(RESUME_SPLITS.values()))
        sf = priors.get("split_family", {}).get(sp) or priors["family"]
        tot_s, tot_f = sum(sf.values()), sum(priors["family"].values())
        w = {f: 0.7 * sf.get(f, 0) / tot_s + 0.3 * priors["family"][f] / tot_f for f in priors["family"]}
        fams = family_plan(k, w)
        rng.shuffle(fams)
        plan += [(sp, f) for f in fams]
    recs = []
    for i, (sp, fam) in enumerate(plan):
        m = sample_meta(rng, f"{prefix}{i:04d}", family=fam, priors=priors, split=sp)
        secs = render_rich(m, rng) if fam in load_bank()["families"] else render_sections(m, rng)
        pdf = out_dir / "pdf" / f"{m.id}.pdf"
        render_pdf(secs, pdf, two_col=m.style["two_col"])
        recs.append({"id": m.id, "meta": asdict(m), "text": sections_to_text(secs), "pdf": pdf.as_posix()})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=260)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/resumes")
    a = ap.parse_args()
    out = Path(a.out)
    priors = load_priors()
    recs = generate(a.n, a.seed, out, priors=priors)
    write_jsonl(out / "resumes.jsonl", recs, readable=True)
    from collections import Counter
    fam = Counter(r["meta"]["family"] for r in recs)
    print(f"wrote {len(recs)} resumes to {out}  (+ resumes_readable.json, pdf/)")
    print("role families:", ", ".join(f"{f} {c}" for f, c in fam.most_common()))
    print("resumes per split:", dict(Counter(r["meta"]["split"] for r in recs)),
          "| targeted at a JD of their own split:", sum(r["meta"]["target_jd"] is not None for r in recs),
          "| with long-tail tools:", sum(bool(r["meta"]["longtail"]) for r in recs),
          "| two-column PDFs:", sum(r["meta"]["style"]["two_col"] for r in recs))


if __name__ == "__main__":
    main()
