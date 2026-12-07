"""Synthetic fresher resumes with known ground truth.

Every name, college, company, email and phone number is generated from the word
lists below; no real person's resume or details are used. Phone numbers use the
reserved-looking "+91 00000 0xxxx" pattern so they cannot be a real number.

Usage: uv run python -m rozgar.gen_resumes --n 260 --seed 7
Writes data/resumes/resumes.jsonl and data/resumes/pdf/<id>.pdf
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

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


def _alias(rng: random.Random, skill: str, p_syn: float) -> str:
    if rng.random() < p_syn:
        opts = [a for a in SKILLS[skill] if len(a) > 2 and a not in ("rest",)]
        if opts:
            a = rng.choice(opts)
            return a if any(ch.isupper() for ch in a) else (a.title() if len(a) > 4 else a.upper())
    return skill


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


def sample_meta(rng: random.Random, rid: str, family: str | None = None, profile: str | None = None) -> ResumeMeta:
    family = family or rng.choice(list(FAMILIES))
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
    profile = profile or rng.choices(["fresher", "interned", "junior", "senior"], [25, 55, 12, 8])[0]
    if profile == "senior":
        grad = rng.randint(2014, 2020)
    elif profile == "junior":
        grad = rng.randint(2021, 2024)
    else:
        grad = rng.choices([2024, 2025, 2026, 2027], [15, 35, 35, 15])[0]
    if deg in ("MCA", "M.Tech", "MBA") and profile in ("fresher", "interned"):
        grad = max(grad, 2025)
    city = rng.choice(list(CITIES))
    m = ResumeMeta(id=rid, family=family, name=f"{rng.choice(FIRST)} {rng.choice(LAST)}", city=city,
                   relocate=rng.random() < 0.3, degree=deg, degree_canon=DEG_CANON[deg], major=major,
                   college=f"{rng.choice(COLLEGE_A)} {rng.choice(COLLEGE_B)}", grad_year=grad, skills=skills)
    company = lambda: f"{rng.choice(CO_A)}{rng.choice(CO_B)} {rng.choice(CO_C)}"
    if profile in ("interned", "junior", "senior"):
        for _ in range(rng.randint(1, 2)):
            y = min(grad, REF_DATE.year) - rng.randint(0, 1)
            mo = rng.randint(1, 10)
            start = (y, mo)
            end = _add_months(y, mo, rng.randint(1, 5))
            if end[0] * 12 + end[1] > REF_DATE.year * 12 + REF_DATE.month:
                end = None
            m.internships.append({"title": rng.choice(fam["titles"]).replace("Intern", "").strip() + " Intern",
                                  "company": company(), "start": start, "end": end})
    if profile in ("junior", "senior"):
        y, mo = grad, rng.randint(6, 9)
        total = rng.randint(13, 30) if profile == "junior" else rng.randint(48, 100)
        n_jobs = 1 if total < 30 else 2
        for j in range(n_jobs):
            dur = total // n_jobs
            start = (y, mo)
            end = _add_months(y, mo, dur - 1)
            last = j == n_jobs - 1
            if last and rng.random() < 0.6 or end[0] * 12 + end[1] > REF_DATE.year * 12 + REF_DATE.month:
                end = None
            title = rng.choice(["Software Engineer", "Senior Software Engineer", "Analyst", "Associate", "Executive",
                                "Team Lead", "Consultant"]) if profile == "senior" else rng.choice(["Associate", "Junior Developer", "Executive", "Analyst"])
            m.jobs.append({"title": title, "company": company(), "start": start, "end": end})
            y, mo = _add_months(y, mo, dur)
            if end is None:
                break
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
        "two_col": rng.random() < 0.35,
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
    secs.append((_h(st, "Projects"), proj))
    # skills block (all skills, possibly stuffed)
    listed = [shown[s] for s in m.skills] + m.stuffed_skills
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


def sections_to_text(secs) -> str:
    out = []
    for h, ls in secs:
        if h:
            out.append(h)
        out.extend(ls)
        out.append("")
    return "\n".join(out).strip()


def render_pdf(secs, path: Path, two_col: bool = False, hidden: str = "", tiny: str = "") -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    W, H = A4
    c = canvas.Canvas(str(path), pagesize=A4)

    def wrap(text: str, width_chars: int) -> list[str]:
        words, lines, cur = text.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > width_chars:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            lines.append(cur)
        return lines or [""]

    def draw_block(blocks, x, y, width_chars, fs=10):
        for h, ls in blocks:
            if h:
                y -= 6
                c.setFont("Helvetica-Bold", fs + 1)
                c.drawString(x, y, h)
                y -= fs + 4
            for i, l in enumerate(ls):
                bold = (h == "" and i == 0)
                c.setFont("Helvetica-Bold" if bold else "Helvetica", (fs + 4) if bold else fs)
                for wl in wrap(l, width_chars):
                    c.drawString(x, y, wl)
                    y -= fs + 3
                    if y < 50:
                        c.showPage()
                        y = H - 50
        return y

    if two_col:
        left = [b for b in secs if b[0] == "" or b[0].lower().strip(":") in ("skills", "education", "summary")]
        right = [b for b in secs if b not in left]
        draw_block(left, 40, H - 50, 38, 9)
        draw_block(right, W / 2 + 15, H - 50, 44, 9)
    else:
        draw_block(secs, 50, H - 50, 95, 10)
    if hidden:   # white text on white background
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica", 8)
        for i, wl in enumerate(wrap(hidden, 110)):
            c.drawString(40, 30 + i * 9, wl)
        c.setFillColorRGB(0, 0, 0)
    if tiny:     # microscopic text
        c.setFont("Helvetica", 1)
        c.drawString(40, 20, tiny)
    c.save()


def generate(n: int, seed: int, out_dir: Path, prefix: str = "R") -> list[dict]:
    rng = random.Random(seed)
    (out_dir / "pdf").mkdir(parents=True, exist_ok=True)
    recs = []
    fams = list(FAMILIES)
    for i in range(n):
        m = sample_meta(rng, f"{prefix}{i:04d}", family=fams[i % len(fams)])
        secs = render_sections(m, rng)
        pdf = out_dir / "pdf" / f"{m.id}.pdf"
        render_pdf(secs, pdf, two_col=m.style["two_col"])
        recs.append({"id": m.id, "meta": asdict(m), "text": sections_to_text(secs), "pdf": str(pdf)})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=260)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/resumes")
    a = ap.parse_args()
    out = Path(a.out)
    recs = generate(a.n, a.seed, out)
    with (out / "resumes.jsonl").open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} resumes to {out}")


if __name__ == "__main__":
    main()
