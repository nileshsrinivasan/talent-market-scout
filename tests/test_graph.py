"""End-to-end graph tests with a FAKE LLM and FAKE jobs API (no keys, no network needed)."""
import json
import uuid

import pytest
from langchain_core.messages import AIMessage

from scout import jobs_api, nodes
from scout.graph import build_graph
from scout.runner import Finished, Paused, resume_run, start_run
from scout.schemas import (BatchSkills, BriefDraft, BroadenedTitles, ClarityCheck, HiringOutlook, HiringRequest,
                           Insight, PostingSkills, Recommendations, SearchPlan)


def make_jobs(n, prefix="a"):
    return [{"id": f"{prefix}{i}", "title": f"Software Engineer {i}", "company": f"Co{i % 7}", "location": "Austin",
             "description": "Python and PostgreSQL", "url": "", "created": "2026-12-08T00:00:00Z",
             "salary_min": 100000 + i * 500, "salary_max": 130000 + i * 500, "salary_is_predicted": False,
             "contract_time": None, "category": None} for i in range(n)]


class FakeEnv:
    def __init__(self, clear=True, jobs_by_call=None, brief_fails=False, market_multiplier=1):
        self.market_multiplier = market_multiplier
        self.clear, self.jobs_by_call, self.calls, self.brief_fails = clear, list(jobs_by_call or [100]), 0, False
        self.brief_fails = brief_fails
        self.asked = 0

    def structured_call(self, schema, messages, attempts=3):
        if schema is ClarityCheck:
            answered = "Answer" in "".join(str(getattr(m, "content", "")) for m in messages) or "A:" in str(messages[-1].content)
            if self.clear or answered:
                return ClarityCheck(is_clear=True, questions=[], reasoning="ok")
            self.asked += 1
            return ClarityCheck(is_clear=False, questions=["Which kind of engineer?", "Which city in Texas?"], reasoning="vague")
        if schema is SearchPlan:
            return SearchPlan(country_code="us", title_variants=["Software Engineer"], title_keywords=["engineer"],
                              location="Austin", assumptions=["mid-level"])
        if schema is BroadenedTitles:
            return BroadenedTitles(title_variants=["Developer"], title_keywords=["engineer", "developer"], rationale="x")
        if schema is BatchSkills:
            ids = [line[1:line.index("]")] for line in messages[-1].content.split("\n\n")]
            return BatchSkills(items=[PostingSkills(posting_id=i, skills=["Postgres", "Python"]) for i in ids])
        if schema is BriefDraft:
            if self.brief_fails:
                from scout.llm import LLMError
                raise LLMError("boom")
            return BriefDraft(
                summary="s", insights=[Insight(finding="f", dimension="demand", n_postings=9999, confidence="High")],
                recommendations=Recommendations(suggested_title="Software Engineer", top_skills=["python", "Made Up Skill"],
                                                salary_band_low=1, salary_band_high=2),
                outlook=HiringOutlook(rating="Competitive", reason="r"))
        raise AssertionError(schema)

    def tool_model(self, tools):
        env = self

        class M:
            def invoke(self, msgs):
                return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": "1", "args": {"what": "Software Engineer", "pages": 2}}])
        return M()

    def fetch(self, what, country, where="", max_days_old=30, pages=2):
        n = self.jobs_by_call[min(self.calls, len(self.jobs_by_call) - 1)]
        self.calls += 1
        if n == "error":
            raise jobs_api.JobsAPIError("rate limited")
        return {"ok": True, "total_matches": n * self.market_multiplier if n else 0, "postings": make_jobs(n, prefix=f"c{self.calls}_"), "warnings": []}


@pytest.fixture
def env(monkeypatch):
    def install(**kw):
        e = FakeEnv(**kw)
        monkeypatch.setattr(nodes, "structured_call", e.structured_call)
        monkeypatch.setattr(nodes, "get_tool_model", e.tool_model)
        monkeypatch.setattr(jobs_api, "fetch_adzuna", e.fetch)
        return e
    return install


REQ = HiringRequest(role="Software Engineer", location="Austin, Texas")


def test_clear_request_skips_pause_and_batches_over_200(env):
    env(clear=True, jobs_by_call=[300])
    res = start_run(build_graph(), REQ, str(uuid.uuid4()))
    assert isinstance(res, Finished)
    b = res.brief
    assert b.stats.demand.n_postings == 300
    assert b.stats.n_analysed_for_skills == 300          # all 8 batches merged
    assert b.run_notes.questions_asked == []
    assert b.insights[0].n_postings == 300 and b.insights[0].confidence == "High"   # clamped + rule-based
    assert b.recommendations.top_skills == ["Python"]                               # invented skill dropped
    assert b.recommendations.salary_band_low > 1                                    # code, not LLM, sets the band
    assert any(s.skill == "PostgreSQL" and s.postings == 300 for s in b.stats.skills)


def test_ambiguous_request_pauses_then_resumes_on_same_thread(env):
    e = env(clear=False, jobs_by_call=[60])
    g, tid = build_graph(), str(uuid.uuid4())
    res = start_run(g, HiringRequest(role="Engineer", location="Texas"), tid)
    assert isinstance(res, Paused) and res.kind == "clarify" and len(res.payload["questions"]) == 2
    res2 = resume_run(g, tid, ["Software engineer", "Austin"])
    assert isinstance(res2, Finished)
    assert [qa.answer for qa in res2.brief.run_notes.questions_asked] == ["Software engineer", "Austin"]
    assert e.asked == 1


def test_bare_generic_role_always_pauses_even_if_llm_says_clear(env):
    env(clear=True, jobs_by_call=[40])                      # the fake AI claims the request is clear
    g, tid = build_graph(), str(uuid.uuid4())
    res = start_run(g, HiringRequest(role="Engineer", location="Texas"), tid)
    assert isinstance(res, Paused) and res.kind == "clarify"
    assert "engineer" in res.payload["questions"][0].lower()
    done = resume_run(g, tid, ["Software engineer"])
    assert isinstance(done, Finished) and done.brief.run_notes.questions_asked[0].answer == "Software engineer"


def test_specific_role_is_not_forced_to_pause(env):
    env(clear=True, jobs_by_call=[40])
    assert isinstance(start_run(build_graph(), HiringRequest(role="Data Analyst", location="Bangalore"),
                                str(uuid.uuid4())), Finished)


def test_broadens_at_most_twice_then_continues(env):
    e = env(clear=True, jobs_by_call=[3, 4, 5])        # always below MIN_POSTINGS
    res = start_run(build_graph(), REQ, str(uuid.uuid4()))
    assert isinstance(res, Finished)
    assert res.brief.run_notes.search_retries == 2 and e.calls == 3
    assert any("broadened" in w for w in res.brief.run_notes.warnings)
    assert any("directional" in w for w in res.brief.run_notes.warnings)   # brief says it continued with few postings


def test_tops_up_when_model_fetches_too_little(env):
    e = env(clear=True, jobs_by_call=[20, 100], market_multiplier=10)   # API says 200 exist, model got 20
    res = start_run(build_graph(), REQ, str(uuid.uuid4()))
    assert isinstance(res, Finished)
    assert e.calls == 2 and res.brief.stats.demand.n_postings == 100    # 120 raw, 20 duplicates removed
    assert any("Top-up" in w for w in res.brief.run_notes.warnings)


def test_zero_postings_gives_honest_brief(env):
    env(clear=True, jobs_by_call=[0])
    res = start_run(build_graph(), REQ, str(uuid.uuid4()))
    assert isinstance(res, Finished) and res.brief.outlook.rating == "Insufficient data"


def test_api_errors_do_not_crash(env):
    env(clear=True, jobs_by_call=["error"])
    res = start_run(build_graph(), REQ, str(uuid.uuid4()))
    assert isinstance(res, Finished)
    assert any("rate limited" in w for w in res.brief.run_notes.warnings)


def test_llm_failure_on_brief_falls_back_to_numbers(env):
    env(clear=True, jobs_by_call=[50], brief_fails=True)
    res = start_run(build_graph(), REQ, str(uuid.uuid4()))
    assert isinstance(res, Finished) and res.brief.stats.demand.n_postings == 50
    assert any("narrative" in w for w in res.brief.run_notes.warnings)


def test_second_pause_plan_approval(env, monkeypatch):
    env(clear=True, jobs_by_call=[40])
    g, tid = build_graph(), str(uuid.uuid4())
    res = start_run(g, REQ, tid, require_plan_approval=True)
    assert isinstance(res, Paused) and res.kind == "approve_plan" and "plan" in res.payload
    assert isinstance(resume_run(g, tid, "ok"), Finished)


def test_vague_answers_never_loop_forever(env):
    e = env(clear=False, jobs_by_call=[40])
    real = e.structured_call

    def stubborn(schema, messages, attempts=3):          # the AI keeps saying "still unclear"
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=False, questions=["Which kind?"], reasoning="vague")
        return real(schema, messages, attempts)
    nodes.structured_call = stubborn
    g, tid = build_graph(), str(uuid.uuid4())
    res = start_run(g, HiringRequest(role="Engineer", location="Texas"), tid)
    for _ in range(5):
        if isinstance(res, Finished):
            break
        res = resume_run(g, tid, ["anything"])
    assert isinstance(res, Finished)                       # gave up asking after 2 rounds and carried on
    assert len(res.brief.run_notes.questions_asked) == 2


def test_unusable_currency_and_remote_details_are_reported(env):
    env(clear=True, jobs_by_call=[40])
    req = HiringRequest(role="Software Engineer", location="Austin", details="remote, pay in INR")
    res = start_run(build_graph(), req, str(uuid.uuid4()))
    warnings = " ".join(res.brief.run_notes.warnings)
    assert "INR" in warnings and "no currency conversion" in warnings and "work arrangement" in warnings


def test_unsupported_location_gives_clear_message(env):
    e = env(clear=True, jobs_by_call=[40])
    from scout.llm import LLMError
    real = e.structured_call

    def fail_plan(schema, messages, attempts=3):
        if schema is SearchPlan:
            raise LLMError("country_code must be one of [...]")
        return real(schema, messages, attempts)
    nodes.structured_call = fail_plan
    with pytest.raises(LLMError) as err:
        start_run(build_graph(), HiringRequest(role="Software Engineer", location="Dubai"), str(uuid.uuid4()))
    assert "outside the countries" in str(err.value)
