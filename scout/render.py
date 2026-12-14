"""Turn a MarketBrief into readable Markdown / JSON files."""
import json
from pathlib import Path

from .schemas import MarketBrief


def _money(v, cur: str) -> str:
    return "n/a" if v is None else f"{cur} {v:,.0f}"


def _pay_line(c) -> str:
    noun = "posting" if c.n_disclosed == 1 else "postings"
    line = f"- Pay disclosed in {c.n_disclosed} {noun} ({c.share_disclosed:.0%})"
    if c.n_disclosed >= 5:
        return (line + f"; median {_money(c.median, c.currency)}, middle 50% "
                f"{_money(c.p25, c.currency)} to {_money(c.p75, c.currency)} per year")
    if c.n_disclosed > 0:
        return line + f"; too few for a reliable range (the {c.n_disclosed} found are around {_money(c.median, c.currency)} per year)"
    return line + "; no pay data to report"


def render_markdown(b: MarketBrief) -> str:
    c, d, r, s = b.stats.compensation, b.stats.demand, b.recommendations, b.stats
    lines = [
        f"# Talent Market Brief: {b.request.role}, {b.request.location}", "",
        "## Summary", b.summary, "",
        f"## Hiring outlook: **{b.outlook.rating}**", b.outlook.reason, "",
        "## Insights", "",
        "| Finding | Area | Postings behind it | Confidence |", "|---|---|---|---|",
    ]
    for i in b.insights:
        lines.append(f"| {i.finding.replace('|', '/')} | {i.dimension} | {i.n_postings} | {i.confidence} |")
    lines += [
        "", "## Recommendations",
        f"- **Suggested job title:** {r.suggested_title}",
        f"- **Salary band (middle 50% of disclosed pay, per year):** "
        f"{_money(r.salary_band_low, r.currency or c.currency)} to {_money(r.salary_band_high, r.currency or c.currency)}",
        f"- **Lead the job description with:** "
        f"{', '.join(r.top_skills) or 'not enough evidence (no skill appears in 3+ postings)'}", "",
        "## Key numbers (computed from the postings)",
        f"- Relevant postings analysed: {d.n_postings} (API reports about {d.market_size_estimate} matches in total)",
        f"- Posted in last 7 days: {d.posted_last_7_days}; last 30 days: {d.posted_last_30_days}; "
        f"median age: {d.median_age_days if d.median_age_days is not None else 'n/a'} days",
        "- Top employers: " + (", ".join(f"{e.name} ({e.postings})" for e in d.top_employers) or "n/a"),
        _pay_line(c),
        "", "**Most requested skills (counted once per posting):**", "",
    ]
    for sk in s.skills[:10]:
        lines.append(f"- {sk.skill}: {sk.postings} {'posting' if sk.postings == 1 else 'postings'} ({sk.share:.0%})")
    n = b.run_notes
    lines += ["", "## Run notes",
              f"- Postings fetched: {n.postings_fetched}; analysed for skills: {n.postings_analysed}; "
              f"search broadened {n.search_retries} time(s)"]
    if n.questions_asked:
        lines.append("- Clarifying questions asked:")
        lines += [f"  - Q: {qa.question}  \n    A: {qa.answer}" for qa in n.questions_asked]
    else:
        lines.append("- Clarifying questions asked: none (request was clear)")
    if n.assumptions:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in n.assumptions]
    if n.warnings:
        lines.append("- Warnings:")
        lines += [f"  - {w}" for w in n.warnings]
    return "\n".join(lines) + "\n"


def save_outputs(folder: str | Path, brief: MarketBrief) -> Path:
    """Write brief.json, brief.md and questions.md into `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    qa = brief.run_notes.questions_asked
    text = "# Clarifying questions\n\n" + (
        "\n".join(f"**Q{i}.** {x.question}\n\n**A{i}.** {x.answer}\n" for i, x in enumerate(qa, 1))
        if qa else "None. The request was clear, so the agent skipped the pause.\n")
    (folder / "questions.md").write_text(text, encoding="utf-8")
    return folder
