"""All settings live here, read from the .env file (or real environment variables)."""
import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "anthropic:claude-sonnet-4-6")
FALLBACK_LLM_MODEL = os.getenv("FALLBACK_LLM_MODEL", "")

# Minimum relevant postings before we stop broadening the search.
MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", "15"))
MAX_SEARCH_RETRIES = 2          # spec: broaden at most twice
MAX_CLARIFY_ROUNDS = 2          # never nag the user forever
MAX_TOOL_CALLS_PER_FETCH = 6    # cap on API calls the model may request per fetch
MAX_POSTINGS = 400              # hard cap to protect cost and context
BATCH_SIZE = 40                 # postings per LLM analysis batch
DESCRIPTION_CHARS = 700         # how much of each description the LLM sees

# Confidence thresholds (documented in README): number of postings behind an insight.
CONF_HIGH_MIN = 30
CONF_MEDIUM_MIN = 10

PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
}


def missing_config() -> list[str]:
    """Names of required environment variables that are not set."""
    missing = []
    provider = LLM_MODEL.split(":")[0] if ":" in LLM_MODEL else "anthropic"
    key = PROVIDER_KEYS.get(provider)
    if key and not os.getenv(key):
        missing.append(key)
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        if not os.getenv(name):
            missing.append(name)
    return missing
