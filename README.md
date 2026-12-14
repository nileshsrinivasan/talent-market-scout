# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph + LangChain**. Give it a hiring request
("Data Analyst, Bangalore") and it returns an evidence-backed market brief: how many jobs are open,
what they pay, which skills employers want, and how hard the role will be to hire.

It asks you questions when the request is vague, fetches **real postings from the Adzuna API**, and every number
in the brief is computed in plain Python from those postings (the LLM writes the narrative, it does not do the maths).

## How it works

```
START → intake → check_clarity ──clear──→ plan_search ─→ [approve_plan*] → fetch_postings
                      │  ▲                                                     │
                 unclear  └──── ask_user (PAUSE: interrupt) ◄──┐               ▼
                      └──────────────────────────────────────────           enough postings?
                                                          yes ◄───────────────┤        no (max 2 retries)
                    analyse_batch ×N (parallel, Send) ◄────────┘               └→ broaden_search → fetch_postings
                           ↓
                     compute_stats → write_brief → END            (* optional second pause)
```

| Node | What it does |
|---|---|
| `intake` | Cleans the request, resets counters |
| `check_clarity` | LLM judges if role + location are specific enough; sets a flag |
| `ask_user` | **Pause #1.** `interrupt()` shows 1-3 questions, resumes with `Command(resume=answers)` |
| `plan_search` | LLM drafts titles, keywords, country, date range, target size |
| `approve_plan` | **Pause #2 (optional).** User approves or edits the plan in plain English |
| `fetch_postings` | Model is bound to the `search_jobs` tool and *decides* the calls; results are de-duplicated and relevance-filtered |
| `broaden_search` | Wider dates, more title variants, then country-wide. At most 2 times |
| `analyse_batch` | LLM extracts skills per posting, 40 postings per batch, batches run in parallel (`Send`) |
| `compute_stats` | Pure Python: demand, salary percentiles, skill counts (once per posting, variants merged) |
| `write_brief` | LLM writes summary/insights/recommendations/outlook as a Pydantic object; code enforces the rules |

**The two routing decisions** are conditional edges: `route_after_clarity` (ask or skip) and `route_after_fetch`
(enough postings, or broaden, or fan out to analysis).

### State (field by field)
Defined in `scout/schemas.py` as `ScoutState`: `request` (input), `require_plan_approval` (2nd pause switch),
`needs_clarification` / `pending_questions` / `clarifications` / `clarify_rounds` (the clarify loop),
`plan` (search plan), `postings` (de-duplicated), `market_size` (API's total match count), `search_retries` (max 2),
`analyses` (one result per parallel batch, merged with a `+` reducer), `stats` (computed numbers),
`brief` + `brief_markdown` (output), `notes` (running log, `+` reducer).

### Rules enforced by code, not by the LLM
- **Confidence tag** per insight, from the number of postings behind it: **High ≥ 30**, **Medium 10-29**, **Low < 10**
  (for pay insights, the count is postings that disclose pay). Thresholds are in `scout/config.py`.
  *Why these numbers:* with fewer than 10 postings, one employer's repeated ad can dominate a skill share or a pay
  median, so the evidence is only directional. From 10 to 29 the picture is usable but should be shared with a caveat.
  At 30 or more, one extra posting moves any share by about 3 points or less. They are pragmatic rules of thumb, not
  statistically derived, and can be changed in one place.
- **Salary band** = middle 50% (25th-75th percentile) of disclosed annual pay, shown only if ≥ 5 postings disclose pay.
- **Skills** in recommendations must exist in the computed skill list; invented ones are dropped.
- **Salaries**: Adzuna's *estimated* salaries are excluded (not real disclosure); values under 500 are treated as hourly
  (×2080); absurd outliers (beyond ¼× to 4× the median) are dropped. Everything is reported in one currency, per year.
- **Hiring outlook**: Favourable / Competitive / Hard to fill, chosen by the LLM from the computed demand statistics.
  Only with **zero** postings the outlook is "Insufficient data" (an honest deviation from the three-value rule).

## Setup

Requires Python 3.10+ (3.12 recommended; very new Python versions may lack pre-built libraries). (New to coding? Read **docs/BEGINNER_GUIDE.md**, it walks through everything.)

```bash
git clone <your-repo-url> && cd talent-scout
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env   → then edit .env with your keys
```

Keys you need: an LLM key (default Anthropic) and a free Adzuna key from https://developer.adzuna.com/.

## Run

```bash
python main.py "Data Analyst" "Bangalore"            # command line (asks questions in the terminal if needed)
python main.py "Engineer" "Texas" --approve-plan     # also pauses to approve the search plan
streamlit run app.py                                  # web UI in your browser
python run_samples.py                                 # regenerate the two sample runs in samples/
pytest                                                # 27 tests, no API keys needed
```

Use another LLM: set `LLM_MODEL=google_genai:gemini-3.5-flash-lite` (+ `pip install langchain-google-genai`, `GOOGLE_API_KEY`; model names are retired over time, so check Google's docs) or `LLM_MODEL=openai:gpt-4o` (+ `pip install langchain-openai`, `OPENAI_API_KEY`). Optional `FALLBACK_LLM_MODEL`
is used if the main model keeps returning malformed output.

## Edge cases handled
| Situation | Behaviour |
|---|---|
| > 200 postings | Split into batches of 40, analysed in parallel, merged |
| Very few postings | Broadens search (max 2×), then continues and says so in the brief |
| Zero postings | Honest "no data" brief, no invented numbers |
| Vague request / vague answer | Asks up to 2 rounds; then proceeds with stated assumptions |
| No / mixed salary data | Reports share disclosed; hourly converted; estimates excluded; band hidden if < 5 |
| API 429 / 5xx / timeout | Exponential backoff (4 attempts), then reported in run notes; a failed page 2+ keeps earlier pages |
| Bad credentials | Fails fast with a clear message |
| Malformed LLM output | Up to 3 retries (error fed back), then fallback model, then degraded brief with numbers only |

## Known limitations
- **Skill evidence is thin.** The free Adzuna API returns only a short snippet of each job ad, so many skills are never seen. The brief recommends a skill only if it appears in at least 3 postings, and says so when none qualifies.
- **Run-to-run variation.** The planner and the tool-calling model choose title keywords and pages slightly differently each run, so the same request can retrieve a different number of postings (we saw 35 to 80 for one request). A top-up step reduces this but does not remove it.
- **Numbers inside the AI narrative are not re-verified by code.** Code enforces counts, confidence tags, the salary band and the skill list, and the "Key numbers" section is computed directly from the postings, but a figure quoted in the summary text comes from the model.
- **Optional details.** Seniority reaches the planner. Currency and remote/on-site preferences cannot be honoured (no conversion, no work-arrangement filter) and the Run notes say so. Only the countries Adzuna covers are supported; other locations stop with a clear message.
- **Free LLM tiers can rate-limit.** If a run fails with a quota error, wait a minute and rerun.
- **Title filtering is loose.** A broad keyword such as "engineer" admits other engineering jobs (e.g. robotics) into a software search.
- Demand-side only: the brief measures job postings, not candidate supply, so the outlook is a judgement from demand signals.
- No currency conversion: pay is in the local currency of the searched country.
- Relevance filtering is by title keywords, which can miss unusual titles or keep a few off-topic ones.
- Skills are extracted from the first ~700 characters of each description; later requirements may be missed.
- Adzuna's `total matches` can include overlapping results across title variants; we report the largest single count.
- `MemorySaver` keeps paused runs in memory only; restarting the app loses them. Use a database checkpointer for production.
- Pay-disclosure rates on Adzuna are low (often under 30%), so salary bands are frequently unavailable.
- Not implemented: long-term memory (LangGraph Store) for user preferences.

## Project layout
```
main.py  app.py  run_samples.py      entry points (CLI, web UI, sample generator)
scout/schemas.py                     all Pydantic models + graph state
scout/graph.py  scout/nodes.py       the LangGraph and its nodes/routers
scout/jobs_api.py                    Adzuna client + @tool search_jobs
scout/analysis.py                    dedupe, salary stats, skill merge, confidence rules (pure Python)
scout/llm.py  scout/prompts.py       model access with retries/fallback; all prompts
scout/render.py  scout/runner.py     Markdown/JSON output; start/pause/resume helper
tests/                               27 tests using a fake LLM and fake jobs API
samples/                             two sample runs (generate with run_samples.py)
WRITEUP.md                           the 1-page write-up
```
