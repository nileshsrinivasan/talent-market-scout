"""The graph's nodes (steps) and routing functions. Each node reads state and returns a PARTIAL update."""
import json
import re
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from . import prompts
from .analysis import (comp_stats, confidence_for, dedupe, demand_stats, filter_relevant, merge_skills)
from .config import (BATCH_SIZE, DESCRIPTION_CHARS, MAX_CLARIFY_ROUNDS, MAX_POSTINGS, MAX_SEARCH_RETRIES,
                     MAX_TOOL_CALLS_PER_FETCH, MIN_POSTINGS)
from .jobs_api import CURRENCY_BY_COUNTRY, search_jobs
from .llm import LLMError, get_tool_model, structured_call
from .render import render_markdown
from .schemas import (BatchSkills, BriefDraft, BroadenedTitles, ClarityCheck, CompStats, DemandStats, MarketBrief,
                      MarketStats, HiringOutlook, Insight, Posting, QA, Recommendations, RunNotes, ScoutState,
                      SearchPlan, SUPPORTED_COUNTRIES)


# ============================================================ 1. intake ======
def intake(state: ScoutState) -> dict:
    """Step 1: normalise the request and set counters to zero."""
    req = state["request"]
    cleaned = req.model_copy(update={
        "role": req.role.strip(), "location": req.location.strip(), "details": req.details.strip()})
    return {"request": cleaned, "clarifications": [], "clarify_rounds": 0, "search_retries": 0,
            "postings": [], "market_size": 0, "notes": []}


# ================================================ 2. clarify (human pause) ===
def _request_text(state: ScoutState) -> str:
    r = state["request"]
    text = f"Role: {r.role or '(missing)'}\nLocation: {r.location or '(missing)'}\nDetails: {r.details or '(none)'}"
    qa = state.get("clarifications", [])
    if qa:
        text += "\n\nQuestions already asked and the user's answers:\n" + "\n".join(
            f"- Q: {x.question}\n  A: {x.answer}" for x in qa)
    return text


# Single broad words that never name a searchable role on their own.
GENERIC_ROLES = {"engineer", "developer", "manager", "analyst", "consultant", "designer", "scientist",
                 "technician", "specialist", "executive", "assistant", "officer", "administrator", "architect"}


def check_clarity(state: ScoutState) -> dict:
    """Decision 1 (part a): is the request clear enough? Sets the flag the router reads."""
    if state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        return {"needs_clarification": False,
                "notes": ["Asked the maximum number of clarifying rounds; continued with explicit assumptions."]}
    notes: list[str] = []
    needs, questions = False, []
    try:
        verdict = structured_call(ClarityCheck, [SystemMessage(prompts.CLARITY_SYSTEM),
                                                 HumanMessage(_request_text(state))])
        questions = [q.strip() for q in verdict.questions if q.strip()][:3]
        needs = (not verdict.is_clear) and bool(questions)
    except LLMError as exc:
        notes.append(f"Clarity check failed ({exc}); relying on the built-in rule only.")

    # Safety net: the LLM verdict varies between runs, so a bare generic role always triggers the pause.
    req = state["request"]
    if (not needs and not state.get("clarifications") and not req.details
            and req.role.strip().lower() in GENERIC_ROLES):
        needs = True
        questions = [f"What specific type of {req.role.strip().lower()} are you looking to hire "
                     f"(for example the field or specialty)?"]
        notes.append(f"'{req.role}' is too broad to search; asked a clarifying question regardless of the AI verdict.")
    out = {"needs_clarification": needs, "pending_questions": questions}
    if notes:
        out["notes"] = notes
    return out


def route_after_clarity(state: ScoutState) -> str:
    """Decision 1 (part b): conditional edge. Ask the user, or go straight to planning."""
    return "ask_user" if state.get("needs_clarification") else "plan_search"


def ask_user(state: ScoutState) -> dict:
    """THE HUMAN-IN-THE-LOOP PAUSE.

    interrupt() freezes the graph here and hands `questions` to whoever is running it.
    When the caller resumes with Command(resume=answers), this node is re-run from the top and
    interrupt() immediately returns the answers instead of pausing. So: no side effects before it.
    """
    questions = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": questions})
    if isinstance(answers, str):
        answers = [answers]
    answers = list(answers) + [""] * (len(questions) - len(answers))
    new_qa = [QA(question=q, answer=(a or "").strip() or "(no answer given)") for q, a in zip(questions, answers)]
    return {"clarifications": state.get("clarifications", []) + new_qa,
            "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "needs_clarification": False}


# ============================================================ 3. plan ========
def plan_search(state: ScoutState) -> dict:
    """Draft the search plan (titles, location, date range, target size) with the LLM."""
    system = prompts.PLAN_SYSTEM.format(today=date.today().isoformat())
    # No silent fallback: guessing a country would produce a confident but wrong brief.
    try:
        plan = structured_call(SearchPlan, [SystemMessage(system), HumanMessage(_request_text(state))])
    except LLMError as exc:
        raise LLMError(
            "Could not build a search plan. The location may be outside the countries the jobs API covers "
            f"({', '.join(sorted(SUPPORTED_COUNTRIES))}), or the AI model failed.\nDetails: {str(exc)[:300]}") from exc
    return {"plan": plan, "search_retries": 0}


def route_after_plan(state: ScoutState) -> str:
    return "approve_plan" if state.get("require_plan_approval") else "fetch_postings"


def approve_plan(state: ScoutState) -> dict:
    """OPTIONAL SECOND PAUSE: the user approves the plan or types an edit in plain English."""
    plan = state["plan"]
    reply = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    reply = (reply or "").strip()
    if reply.lower() in {"", "ok", "okay", "yes", "y", "approve", "approved", "looks good"}:
        return {"notes": ["User approved the search plan."]}
    try:
        revised = structured_call(SearchPlan, [
            SystemMessage(prompts.PLAN_EDIT_SYSTEM),
            HumanMessage(f"Current plan:\n{plan.model_dump_json()}\n\nUser instruction: {reply}")])
        return {"plan": revised, "notes": [f"User edited the search plan: '{reply}'"]}
    except LLMError:
        return {"notes": [f"Could not apply the plan edit '{reply}'; kept the original plan."]}


# ============================================================ 3b. fetch ======
def fetch_postings(state: ScoutState) -> dict:
    """Tool calling: the model decides which search_jobs calls to make; we run them and merge results."""
    plan = state["plan"]
    notes: list[str] = []
    task = (f"Plan:\n{plan.model_dump_json(indent=2)}\n"
            f"Make the search_jobs calls now (country '{plan.country_code}', where '{plan.location}').")
    try:
        ai = get_tool_model([search_jobs]).invoke([SystemMessage(prompts.FETCH_SYSTEM), HumanMessage(task)])
        calls = list(getattr(ai, "tool_calls", None) or [])
    except Exception as exc:
        calls = []
        notes.append(f"Tool-calling model failed ({type(exc).__name__}); used a default search.")
    if not calls:
        notes.append("Model made no tool call; ran a default search on the first title variant.")
        calls = [{"name": "search_jobs", "args": {"what": plan.title_variants[0], "pages": 2}}]

    raw: list[dict] = []
    market = 0

    def run_call(args: dict) -> None:
        """Run one search_jobs call, with the plan's guard rails applied. Never raises."""
        nonlocal market
        args = dict(args)
        args["country"] = plan.country_code        # guard rails: the plan owns country and date range
        args["max_days_old"] = plan.max_days_old
        if not plan.location:
            args["where"] = ""
        else:
            args.setdefault("where", plan.location)
        try:
            out = json.loads(search_jobs.invoke(args))
        except Exception as exc:                    # bad arguments from the model, etc.
            out = {"ok": False, "error": f"tool call failed: {exc}"}
        if not out.get("ok"):
            notes.append(f"Jobs API problem for '{args.get('what')}': {out.get('error')}")
            return
        market = max(market, int(out.get("total_matches", 0)))
        raw.extend(out.get("postings", []))
        notes.extend(out.get("warnings", []))

    for call in calls[:MAX_TOOL_CALLS_PER_FETCH]:
        run_call(call.get("args") or {})

    # Safety net: the model sometimes asks for just one page. If the API says many more postings
    # exist than we fetched, top up (duplicates are removed below) so every run has a similar evidence base.
    if len(raw) < plan.target_postings and market > len(raw):
        pages = min(6, -(-plan.target_postings // 50))
        notes.append(f"Top-up: model fetched {len(raw)} postings but the API reports {market} matches; "
                     f"fetched more pages to approach the target of {plan.target_postings}.")
        run_call({"what": plan.title_variants[0], "pages": pages})

    fetched = [Posting(**p) for p in raw]
    relevant = filter_relevant(fetched, plan.title_keywords)
    merged = dedupe(list(state.get("postings", [])) + relevant)[:MAX_POSTINGS]
    notes.append(f"Fetch: {len(fetched)} raw, {len(fetched) - len(relevant)} dropped as off-topic by title, "
                 f"{len(merged)} unique relevant postings in total.")
    return {"postings": merged, "market_size": max(market, state.get("market_size", 0)), "notes": notes}


def route_after_fetch(state: ScoutState):
    """Decision 2: enough postings? If not, broaden (max 2 times). Otherwise fan out to analysis batches."""
    postings = state.get("postings", [])
    if len(postings) < MIN_POSTINGS and state.get("search_retries", 0) < MAX_SEARCH_RETRIES:
        return "broaden_search"
    if not postings:
        return "compute_stats"          # nothing to analyse: skip straight to an honest "no data" brief
    batches = [postings[i:i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]
    return [Send("analyse_batch", {"postings": [p.model_dump() for p in b]}) for b in batches]


def broaden_search(state: ScoutState) -> dict:
    """Retry loop: wider dates, more title variants, and on the 2nd retry drop the location."""
    plan = state["plan"]
    retries = state.get("search_retries", 0) + 1
    titles, keywords = list(plan.title_variants), list(plan.title_keywords)
    try:
        extra = structured_call(BroadenedTitles, [
            SystemMessage(prompts.BROADEN_SYSTEM),
            HumanMessage(f"Original plan:\n{plan.model_dump_json()}\nRelevant postings found so far: "
                         f"{len(state.get('postings', []))}")])
        titles = list(dict.fromkeys(titles + extra.title_variants))[:6]
        keywords = list(dict.fromkeys(keywords + [k.lower() for k in extra.title_keywords]))
    except LLMError:
        pass
    new_plan = plan.model_copy(update={
        "title_variants": titles, "title_keywords": keywords,
        "max_days_old": min(plan.max_days_old * 2, 180),
        "location": "" if retries >= 2 else plan.location})
    what = f"wider date range ({new_plan.max_days_old} days)" + (", country-wide" if not new_plan.location else "")
    return {"plan": new_plan, "search_retries": retries,
            "notes": [f"Only {len(state.get('postings', []))} relevant postings, so broadened the search "
                      f"(retry {retries}/{MAX_SEARCH_RETRIES}): {what}, {len(titles)} title variants."]}


# ============================================================ 4. analyse =====
def analyse_batch(payload: dict) -> dict:
    """Runs once per batch, in parallel (Send API). Extracts skills per posting with the LLM."""
    postings = [Posting(**p) for p in payload["postings"]]
    listing = "\n\n".join(f"[{p.id}] {p.title} at {p.company}\n{p.description[:DESCRIPTION_CHARS]}" for p in postings)
    try:
        result = structured_call(BatchSkills, [SystemMessage(prompts.SKILLS_SYSTEM), HumanMessage(listing)])
        return {"analyses": [result]}
    except LLMError as exc:
        return {"notes": [f"One analysis batch of {len(postings)} postings failed and was skipped: {exc}"]}


_CURRENCY_RE = re.compile(r"\b(USD|INR|EUR|GBP|CAD|AUD|NZD|SGD|ZAR|BRL|MXN|PLN|CHF)\b", re.I)
_REMOTE_RE = re.compile(r"\b(remote|work from home|hybrid|on-?site)\b", re.I)


def _detail_notes(details: str, currency: str) -> list[str]:
    """Optional details we accept but cannot fully honour: say so instead of silently ignoring them."""
    notes = []
    wanted = {m.upper() for m in _CURRENCY_RE.findall(details or "")}
    if wanted and currency and currency not in wanted:
        notes.append(f"Pay was requested in {', '.join(sorted(wanted))}, but the jobs API reports pay in {currency} "
                     f"for this country and no currency conversion is done: all figures are in {currency}.")
    if _REMOTE_RE.search(details or ""):
        notes.append("A remote/on-site preference was given, but the jobs API cannot filter by work arrangement, "
                     "so postings were not filtered by it.")
    return notes


def compute_stats(state: ScoutState) -> dict:
    """Merge the batches and compute every number in plain Python (no LLM)."""
    postings = state.get("postings", [])
    currency = CURRENCY_BY_COUNTRY.get(state["plan"].country_code, "") if state.get("plan") else ""
    skills, n_analysed = merge_skills(state.get("analyses", []), {p.id for p in postings})
    stats = MarketStats(demand=demand_stats(postings, state.get("market_size", 0)),
                        compensation=comp_stats(postings, currency),
                        skills=skills, n_analysed_for_skills=n_analysed)
    out: dict = {"stats": stats}
    detail_notes = _detail_notes(state["request"].details, currency)
    if detail_notes:
        out["notes"] = detail_notes
    if len(postings) < MIN_POSTINGS:   # spec: continue with what we have, and say so in the brief
        out["notes"] = out.get("notes", []) + [f"Only {len(postings)} relevant postings were found (minimum wanted: {MIN_POSTINGS}) after "
                        f"{state.get('search_retries', 0)} broadening attempt(s), so every finding is directional."]
    return out


# ============================================================ 5. brief =======
def _run_notes(state: ScoutState, stats: MarketStats) -> RunNotes:
    plan = state.get("plan")
    return RunNotes(
        questions_asked=state.get("clarifications", []),
        postings_fetched=len(state.get("postings", [])),
        postings_analysed=stats.n_analysed_for_skills,
        search_retries=state.get("search_retries", 0),
        assumptions=plan.assumptions if plan else [],
        warnings=state.get("notes", []),
    )


def _enforce_rules(draft: BriefDraft, stats: MarketStats) -> BriefDraft:
    """Code overrides the LLM wherever a rule exists: confidence, salary band, skills, counts."""
    total = stats.demand.n_postings
    comp = stats.compensation
    for ins in draft.insights:
        cap = comp.n_disclosed if ins.dimension == "compensation" else total
        ins.n_postings = max(0, min(ins.n_postings, cap))
        ins.confidence = confidence_for(ins.n_postings)
    rec = draft.recommendations
    min_support = max(3, round(0.05 * total))      # a skill in only 1-2 postings is not a recommendation
    allowed = {s.skill.lower(): s.skill for s in stats.skills if s.postings >= min_support}
    rec.top_skills = [allowed[s.lower()] for s in rec.top_skills if s.lower() in allowed][:8] \
        or list(allowed.values())[:5]          # empty if no skill has enough support
    rec.currency = comp.currency
    if comp.n_disclosed >= 5 and comp.p25 is not None:
        rec.salary_band_low, rec.salary_band_high = comp.p25, comp.p75
    else:
        rec.salary_band_low = rec.salary_band_high = None
    if draft.outlook.rating == "Insufficient data":
        draft.outlook.rating = "Competitive"
    return draft


def write_brief(state: ScoutState) -> dict:
    """Step 5: the LLM writes the narrative from verified statistics; code adds notes and enforces rules."""
    stats = state["stats"]
    req = state["request"]
    notes = _run_notes(state, stats)

    if stats.demand.n_postings == 0:
        brief = MarketBrief(
            request=req, stats=stats, run_notes=notes,
            summary=f"No usable postings were found for {req.role} in {req.location or 'the selected area'}, "
                    "so no market conclusions can be drawn.",
            insights=[Insight(finding="No relevant postings were retrieved, even after broadening the search.",
                              dimension="demand", n_postings=0, confidence="Low")],
            recommendations=Recommendations(suggested_title=req.role, top_skills=[], currency=stats.compensation.currency),
            outlook=HiringOutlook(rating="Insufficient data", reason="No postings to base an outlook on."))
        return {"brief": brief, "brief_markdown": render_markdown(brief)}

    human = (f"REQUEST\n{_request_text(state)}\n\nSEARCH PLAN ASSUMPTIONS\n{state['plan'].assumptions}\n\n"
             f"RUN NOTES\n{state.get('notes', [])}\n\nSTATISTICS (JSON)\n{stats.model_dump_json(indent=1)}")
    try:
        draft = structured_call(BriefDraft, [SystemMessage(prompts.BRIEF_SYSTEM), HumanMessage(human)])
        draft = _enforce_rules(draft, stats)
        if not draft.recommendations.top_skills:
            notes.warnings.append(
                "No skill appears in enough postings (3 or more) to recommend one. Job-ad snippets from the "
                "API are short, so skill evidence is thin.")
    except LLMError as exc:
        notes.warnings.append(f"The LLM could not write the narrative ({exc}); showing computed numbers only.")
        draft = BriefDraft(
            summary=f"{stats.demand.n_postings} relevant postings were analysed; see the key numbers below.",
            insights=[], recommendations=Recommendations(suggested_title=req.role, currency=stats.compensation.currency,
                                                         top_skills=[s.skill for s in stats.skills[:5]]),
            outlook=HiringOutlook(rating="Competitive", reason="Narrative unavailable; default rating, not evidence-based."))
        draft = _enforce_rules(draft, stats)
    brief = MarketBrief(request=req, summary=draft.summary, insights=draft.insights,
                        recommendations=draft.recommendations, outlook=draft.outlook, stats=stats, run_notes=notes)
    return {"brief": brief, "brief_markdown": render_markdown(brief)}
