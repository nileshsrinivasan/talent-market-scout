from scout.nodes import _enforce_rules
from scout.schemas import (BriefDraft, CompStats, DemandStats, HiringOutlook, Insight, MarketStats,
                           Recommendations, SkillCount)


def _stats(skill_postings, total=33):
    return MarketStats(
        demand=DemandStats(n_postings=total, market_size_estimate=total, posted_last_7_days=0, posted_last_30_days=total),
        compensation=CompStats(currency="USD", n_disclosed=0, share_disclosed=0.0),
        skills=[SkillCount(skill=n, postings=c, share=round(c / total, 3)) for n, c in skill_postings])


def _draft(skills):
    return BriefDraft(
        summary="s", insights=[Insight(finding="f", dimension="skills", n_postings=5, confidence="High")],
        recommendations=Recommendations(suggested_title="X", top_skills=skills),
        outlook=HiringOutlook(rating="Competitive", reason="r"))


def test_no_skill_recommended_when_support_too_thin():
    out = _enforce_rules(_draft(["Java", "dbt"]), _stats([("Java", 2), ("dbt", 2)]))
    assert out.recommendations.top_skills == []          # 2 postings is not enough evidence


def test_well_supported_skills_are_kept_and_weak_ones_dropped():
    out = _enforce_rules(_draft(["SQL", "dbt"]), _stats([("SQL", 9), ("dbt", 2)]))
    assert out.recommendations.top_skills == ["SQL"]


def test_confidence_comes_from_code_not_the_llm():
    out = _enforce_rules(_draft(["SQL"]), _stats([("SQL", 9)]))
    assert out.insights[0].confidence == "Low"           # LLM said High, but only 5 postings back it
