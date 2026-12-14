"""Pure-Python maths: de-duplication, salary stats, skill merging, confidence rules.

No LLM is used here on purpose: every number in the brief comes from these functions,
so it can be traced back to real postings and unit-tested.
"""
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from .config import CONF_HIGH_MIN, CONF_MEDIUM_MIN
from .schemas import (BatchSkills, CompStats, DemandStats, EmployerCount, Posting, SkillCount)

HOURS_PER_YEAR = 2080
HOURLY_THRESHOLD = 500  # an "annual" salary below this is really an hourly rate


# ---------------------------------------------------------------- postings ----
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe(postings: list[Posting]) -> list[Posting]:
    """Remove repeats: same API id, or same title + company + location (re-posted ads)."""
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (_norm(p.title), _norm(p.company), _norm(p.location))
        if (p.id and p.id in seen_ids) or key in seen_keys:
            continue
        if p.id:
            seen_ids.add(p.id)
        seen_keys.add(key)
        out.append(p)
    return out


def filter_relevant(postings: list[Posting], keywords: list[str]) -> list[Posting]:
    """Keep postings whose title contains any keyword. No keywords = keep all."""
    kws = [k.lower().strip() for k in keywords if k.strip()]
    if not kws:
        return postings
    return [p for p in postings if any(k in p.title.lower() for k in kws)]


def _age_days(created: str, now: datetime) -> Optional[float]:
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max((now - dt).total_seconds() / 86400, 0.0)


# ------------------------------------------------------------------ stats -----
def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty list")
    pos = (len(sorted_vals) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def demand_stats(postings: list[Posting], market_size: int, now: Optional[datetime] = None) -> DemandStats:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.created, now) for p in postings) if a is not None]
    employers = Counter(p.company.strip() for p in postings if p.company.strip())
    return DemandStats(
        n_postings=len(postings),
        market_size_estimate=max(market_size, len(postings)),
        posted_last_7_days=sum(1 for a in ages if a <= 7),
        posted_last_30_days=sum(1 for a in ages if a <= 30),
        median_age_days=round(percentile(sorted(ages), 0.5), 1) if ages else None,
        top_employers=[EmployerCount(name=n, postings=c) for n, c in employers.most_common(5)],
    )


def comp_stats(postings: list[Posting], currency: str) -> CompStats:
    """Annual salary stats from DISCLOSED pay only (API-estimated salaries are excluded)."""
    midpoints, predicted, hourly = [], 0, 0
    for p in postings:
        vals = [v for v in (p.salary_min, p.salary_max) if v and v > 0]
        if not vals:
            continue
        if p.salary_is_predicted:
            predicted += 1
            continue
        mid = sum(vals) / len(vals)
        if mid < HOURLY_THRESHOLD:
            mid *= HOURS_PER_YEAR
            hourly += 1
        midpoints.append(mid)

    dropped = 0
    if len(midpoints) >= 5:  # remove absurd values (typos, monthly figures, etc.)
        med = percentile(sorted(midpoints), 0.5)
        kept = [m for m in midpoints if med / 4 <= m <= med * 4]
        dropped, midpoints = len(midpoints) - len(kept), kept

    n = len(postings)
    base = dict(currency=currency, n_predicted_excluded=predicted,
                n_outliers_dropped=dropped, n_hourly_converted=hourly)
    if not midpoints:
        return CompStats(n_disclosed=0, share_disclosed=0.0, **base)
    s = sorted(midpoints)
    return CompStats(
        n_disclosed=len(s), share_disclosed=round(len(s) / n, 3) if n else 0.0,
        median=round(percentile(s, 0.5)), p25=round(percentile(s, 0.25)),
        p75=round(percentile(s, 0.75)), **base,
    )


# ----------------------------------------------------------------- skills -----
# Spelling variants merged into one canonical skill. key = lowercase letters/digits only.
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgresqldatabase": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "msexcel": "Excel", "microsoftexcel": "Excel", "excel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "msbi": "Power BI",
    "mysql": "MySQL", "sqlserver": "SQL Server", "mssql": "SQL Server", "microsoftsqlserver": "SQL Server",
    "sql": "SQL", "structuredquerylanguage": "SQL",
    "py": "Python", "python": "Python", "python3": "Python",
    "golang": "Go", "nodejs": "Node.js", "node": "Node.js",
    "reactjs": "React", "react": "React", "angularjs": "Angular", "vuejs": "Vue.js",
    "aws": "AWS", "amazonwebservices": "AWS", "gcp": "GCP", "googlecloud": "GCP",
    "googlecloudplatform": "GCP", "azure": "Azure", "microsoftazure": "Azure",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "ai": "AI", "artificialintelligence": "AI", "nlp": "NLP", "naturallanguageprocessing": "NLP",
    "tableau": "Tableau", "powerpoint": "PowerPoint", "mspowerpoint": "PowerPoint",
    "cicd": "CI/CD", "docker": "Docker", "git": "Git", "github": "GitHub",
    "restapi": "REST APIs", "restapis": "REST APIs", "restfulapi": "REST APIs", "restfulapis": "REST APIs",
}


def skill_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", raw.lower())


def merge_skills(batches: list[BatchSkills], valid_ids: set[str]) -> tuple[list[SkillCount], int]:
    """Count each skill ONCE per posting, merging spelling variants.

    Returns (skills sorted by popularity, number of postings that were analysed).
    """
    per_posting: dict[str, set[str]] = {}
    spellings: dict[str, Counter] = {}
    for batch in batches:
        for item in batch.items:
            if item.posting_id not in valid_ids:
                continue  # model hallucinated an id
            keys = per_posting.setdefault(item.posting_id, set())
            for raw in item.skills:
                raw = raw.strip()
                k = skill_key(raw)
                if not k or len(raw) > 60:
                    continue
                k = skill_key(SKILL_ALIASES[k]) if k in SKILL_ALIASES else k
                keys.add(k)
                spellings.setdefault(k, Counter())[raw] += 1

    def display(k: str) -> str:
        for alias, canon in SKILL_ALIASES.items():
            if skill_key(canon) == k:
                return canon
        return spellings[k].most_common(1)[0][0]

    counts = Counter(k for ks in per_posting.values() for k in ks)
    n = len(per_posting)
    skills = [SkillCount(skill=display(k), postings=c, share=round(c / n, 3)) for k, c in counts.most_common(25)]
    return skills, n


# ------------------------------------------------------------- confidence -----
def confidence_for(n_postings: int) -> str:
    """High >= 30 postings, Medium 10-29, Low < 10. Set in config.py."""
    if n_postings >= CONF_HIGH_MIN:
        return "High"
    if n_postings >= CONF_MEDIUM_MIN:
        return "Medium"
    return "Low"
