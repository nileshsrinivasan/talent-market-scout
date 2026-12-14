"""Every data shape in the project: API data, LLM outputs, the brief, and the graph state."""
import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator

SUPPORTED_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}

# ----------------------------------------------------------------------------
# Inputs and clarification
# ----------------------------------------------------------------------------


class HiringRequest(BaseModel):
    role: str
    location: str
    details: str = ""


class QA(BaseModel):
    question: str
    answer: str


class ClarityCheck(BaseModel):
    """LLM verdict: is the request specific enough to search for?"""
    is_clear: bool = Field(description="True only if role AND location are specific enough to search.")
    questions: list[str] = Field(
        default_factory=list,
        description="If not clear: 1-3 short, targeted questions. Empty if clear.",
    )
    reasoning: str = Field(description="One sentence explaining the verdict.")


# ----------------------------------------------------------------------------
# Search plan
# ----------------------------------------------------------------------------


class SearchPlan(BaseModel):
    country_code: str = Field(description="Two-letter Adzuna country code, e.g. 'us', 'in', 'gb'.")
    title_variants: list[str] = Field(description="2-4 job-title variants to search, most important first.")
    title_keywords: list[str] = Field(
        description="Lowercase words; a posting is relevant if its title contains ANY of them."
    )
    location: str = Field(description="City/state to search in. Empty string means country-wide.")
    max_days_old: int = Field(default=30, description="Only postings newer than this many days.")
    target_postings: int = Field(default=100, description="How many postings we would like.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made about the request.")

    @field_validator("country_code")
    @classmethod
    def _valid_country(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in SUPPORTED_COUNTRIES:
            raise ValueError(f"country_code must be one of {sorted(SUPPORTED_COUNTRIES)}")
        return v

    @field_validator("title_variants")
    @classmethod
    def _need_titles(cls, v: list[str]) -> list[str]:
        v = [t.strip() for t in v if t.strip()]
        if not v:
            raise ValueError("need at least one title variant")
        return v


class BroadenedTitles(BaseModel):
    title_variants: list[str] = Field(description="Extra, broader or synonym titles to try.")
    title_keywords: list[str] = Field(description="Updated lowercase title keywords (superset of before).")
    rationale: str


# ----------------------------------------------------------------------------
# Postings
# ----------------------------------------------------------------------------


class Posting(BaseModel):
    id: str
    title: str
    company: str = ""
    location: str = ""
    description: str = ""
    url: str = ""
    created: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    contract_time: Optional[str] = None
    category: Optional[str] = None


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(description="Concrete skills/tools/technologies/certifications required.")


class BatchSkills(BaseModel):
    items: list[PostingSkills]


# ----------------------------------------------------------------------------
# Computed statistics (all produced by plain Python so numbers are traceable)
# ----------------------------------------------------------------------------


class EmployerCount(BaseModel):
    name: str
    postings: int


class DemandStats(BaseModel):
    n_postings: int
    market_size_estimate: int = Field(description="Largest 'total matches' count the API reported.")
    posted_last_7_days: int
    posted_last_30_days: int
    median_age_days: Optional[float] = None
    top_employers: list[EmployerCount] = Field(default_factory=list)


class CompStats(BaseModel):
    currency: str
    period: str = "year"
    n_disclosed: int
    share_disclosed: float
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    n_predicted_excluded: int = 0
    n_outliers_dropped: int = 0
    n_hourly_converted: int = 0


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float


class MarketStats(BaseModel):
    demand: DemandStats
    compensation: CompStats
    skills: list[SkillCount]
    n_analysed_for_skills: int = 0


# ----------------------------------------------------------------------------
# The brief
# ----------------------------------------------------------------------------

Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill", "Insufficient data"]


class Insight(BaseModel):
    finding: str = Field(description="One specific finding that uses numbers from the statistics.")
    dimension: Literal["demand", "compensation", "skills", "other"]
    n_postings: int = Field(description="How many postings this finding is based on.")
    confidence: Confidence = Field(description="Will be re-checked by code against fixed thresholds.")


class Recommendations(BaseModel):
    suggested_title: str
    salary_band_low: Optional[float] = None
    salary_band_high: Optional[float] = None
    currency: str = ""
    top_skills: list[str] = Field(description="3-8 skills to lead the job description with.")


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str = Field(description="One line, citing numbers.")


class BriefDraft(BaseModel):
    """What the LLM writes. Code adds the run notes and statistics around it."""
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[Insight]
    recommendations: Recommendations
    outlook: HiringOutlook


class RunNotes(BaseModel):
    questions_asked: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    search_retries: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: HiringOutlook
    stats: MarketStats
    run_notes: RunNotes


# ----------------------------------------------------------------------------
# Graph state
# ----------------------------------------------------------------------------


class ScoutState(TypedDict, total=False):
    # inputs
    request: HiringRequest                 # what the user asked for
    require_plan_approval: bool            # enables the optional 2nd pause
    # clarification loop
    needs_clarification: bool              # routing flag set by check_clarity
    pending_questions: list[str]           # questions shown to the user during the pause
    clarifications: list[QA]               # all question/answer pairs so far
    clarify_rounds: int                    # how many times we have paused to ask
    # search + fetch
    plan: SearchPlan                       # the search plan
    postings: list[Posting]                # de-duplicated, relevance-filtered postings
    market_size: int                       # API's reported total matches (demand proxy)
    search_retries: int                    # how many times we broadened (max 2)
    # analysis
    analyses: Annotated[list[BatchSkills], operator.add]  # one entry per parallel batch (merged by +)
    stats: MarketStats                     # numbers computed by code
    # output
    brief: MarketBrief
    brief_markdown: str
    notes: Annotated[list[str], operator.add]  # running log of decisions/warnings (merged by +)
