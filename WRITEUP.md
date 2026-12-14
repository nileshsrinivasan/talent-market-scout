# Talent Market Scout Agent: Write-up

**Architecture.** A LangGraph `StateGraph` over a typed `ScoutState` (request, clarifications, plan, postings, stats, brief, run notes).
Small nodes (intake, clarity check, plan, fetch, broaden, analyse, stats, brief) keep each decision visible and testable. The two
routing decisions are conditional edges, not prompt logic: *request clear?* and *enough postings?* (broaden at most twice, then continue
and say so). Skill extraction fans out with `Send`, one parallel task per 40 postings, merged by a `+` reducer. The key design choice is a
**split of duties**: the LLM does language work (judging clarity, planning, tool calls, extracting skills, writing the narrative) while plain
Python computes every number (de-duplication, salary percentiles, skill counts, confidence tags, salary band), so figures trace to real
postings and are unit-tested without an LLM. Output is Pydantic-validated, and code overrides the model wherever a rule exists. Confidence:
High ≥ 30 postings, Medium 10-29, Low < 10. These are rules of thumb: below 10 one repeated ad can dominate a share; at 30+ one extra
posting moves a share by about 3 points or less.

**Human-in-the-loop.** `ask_user` calls `interrupt({questions})`; `MemorySaver` checkpoints the run under a `thread_id`. The CLI or Streamlit UI
reads the pause from graph state, shows 1-3 questions, and resumes with `Command(resume=answers)` on the same thread. LangGraph re-runs the
node from the top and `interrupt()` returns the answers, so nothing with side effects precedes it. The clarity check then runs again (max 2
rounds, then the planner proceeds with written assumptions). A bare generic role such as "Engineer" always pauses, because the AI's verdict
alone proved inconsistent. An optional second pause lets the user approve or edit the search plan in plain English.

**Failure modes (observed).** (1) *Run-to-run variance:* one request retrieved 80, 35, 66 and 46 postings across runs, because the LLM picks
different keywords and page counts; a deterministic top-up fetch narrowed this, but did not remove it. (2) *Thin skill evidence:* Adzuna returns only
a short snippet per ad, so most skills are missed; one big employer (Deloitte, 10 of 51 postings) skewed a skills list, so skills need support in
3+ postings or the brief says "not enough evidence". (3) *Loose relevance:* a title keyword like "engineer" admits robotics jobs into a software
search. (4) *Sparse pay:* Adzuna's own estimates are excluded, leaving 1-32 disclosed salaries; bands are hidden below 5; the hourly heuristic and
outlier trimming are guesses. (5) *The outlook is a judgement* from demand data only; candidate supply is never measured, and it flipped between
runs until I changed the prompt. (6) Numbers quoted inside the AI narrative are not re-verified by code (the "Key numbers" section is). (7) No currency
conversion or remote filter; the notes say so. (8) A retired model name once made every LLM step fail and the first version silently assumed the US;
it now stops with a clear message.

**What's next.** A persistent checkpointer (SQLite/Postgres) and a deployed app; relevance scoring with embeddings instead of title keywords;
checking every extracted skill appears in the posting text; capping postings per employer when counting skills; verifying numbers in the narrative
against the statistics; a skills taxonomy (e.g. ESCO); currency conversion; supply-side signals for a stronger outlook; a LangGraph `Store` to
remember preferences such as currency; and a hand-labelled evaluation set to measure extraction accuracy.
