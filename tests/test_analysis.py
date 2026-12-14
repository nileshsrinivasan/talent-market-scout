from scout.analysis import comp_stats, confidence_for, dedupe, filter_relevant, merge_skills, percentile
from scout.schemas import BatchSkills, Posting, PostingSkills


def P(i, title="Data Analyst", company="Acme", loc="Pune", lo=None, hi=None, pred=False):
    return Posting(id=str(i), title=title, company=company, location=loc, salary_min=lo, salary_max=hi,
                   salary_is_predicted=pred, created="2026-12-10T00:00:00Z")


def test_dedupe_by_id_and_by_repost():
    out = dedupe([P(1), P(1), P(2, company="Acme "), P(3, company="Other")])
    assert [p.id for p in out] == ["1", "3"]  # id 2 is a re-post of id 1


def test_filter_relevant():
    posts = [P(1, "Data Analyst"), P(2, "Truck Driver")]
    assert [p.id for p in filter_relevant(posts, ["analyst"])] == ["1"]
    assert len(filter_relevant(posts, [])) == 2


def test_comp_excludes_predicted_and_converts_hourly():
    posts = [P(i, lo=900000 + i * 1000, hi=1100000 + i * 1000) for i in range(6)]
    posts += [P(10, lo=500000, hi=500000, pred=True), P(11, lo=40, hi=50), P(12)]
    c = comp_stats(posts, "INR")
    assert c.n_predicted_excluded == 1
    assert c.n_hourly_converted == 1
    assert c.n_disclosed + c.n_outliers_dropped == 7  # 6 normal + 1 hourly (then maybe dropped as outlier)
    assert 0 < c.share_disclosed <= 1


def test_comp_no_salary_at_all():
    c = comp_stats([P(1), P(2)], "USD")
    assert c.n_disclosed == 0 and c.median is None and c.share_disclosed == 0.0


def test_skills_merge_variants_and_count_once_per_posting():
    b = BatchSkills(items=[
        PostingSkills(posting_id="1", skills=["Postgres", "PostgreSQL", "SQL"]),   # same skill twice in one posting
        PostingSkills(posting_id="2", skills=["PostgreSQL", "Python"]),
        PostingSkills(posting_id="999", skills=["Hallucinated"]),                  # unknown id ignored
    ])
    skills, n = merge_skills([b], {"1", "2"})
    by = {s.skill: s.postings for s in skills}
    assert by["PostgreSQL"] == 2 and by["SQL"] == 1 and "Hallucinated" not in by and n == 2


def test_confidence_thresholds():
    assert confidence_for(45) == "High" and confidence_for(30) == "High"
    assert confidence_for(29) == "Medium" and confidence_for(10) == "Medium"
    assert confidence_for(9) == "Low" and confidence_for(0) == "Low"


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([10], 0.25) == 10
