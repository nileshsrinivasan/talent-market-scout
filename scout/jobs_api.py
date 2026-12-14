"""Adzuna jobs API client, exposed to the LLM as a LangChain tool."""
import json
import os
import re
import time

import requests
from langchain_core.tools import tool

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
PAGE_SIZE = 50

CURRENCY_BY_COUNTRY = {
    "us": "USD", "gb": "GBP", "in": "INR", "au": "AUD", "ca": "CAD", "nz": "NZD",
    "sg": "SGD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "de": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
}


class JobsAPIError(Exception):
    """Raised for any jobs-API problem we could not recover from."""


def _clean(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _get(url: str, params: dict, max_attempts: int = 4) -> dict:
    """GET with timeout and exponential backoff for rate limits / server errors."""
    last_error = "unknown error"
    for attempt in range(max_attempts):
        wait = min(2 ** attempt, 8)
        try:
            resp = requests.get(url, params=params, timeout=15)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = f"network problem ({type(exc).__name__})"
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    last_error = "API returned invalid JSON"
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {resp.status_code} (rate limit or server error)"
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    wait = min(int(retry_after), 15)
            elif resp.status_code in (401, 403):
                raise JobsAPIError("Adzuna rejected the credentials. Check ADZUNA_APP_ID / ADZUNA_APP_KEY.")
            else:
                raise JobsAPIError(f"Adzuna error HTTP {resp.status_code}: {resp.text[:160]}")
        if attempt < max_attempts - 1:
            time.sleep(wait)
    raise JobsAPIError(f"Gave up after {max_attempts} attempts: {last_error}")


def _to_posting(r: dict) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": _clean(r.get("title", "")),
        "company": (r.get("company") or {}).get("display_name", "") or "",
        "location": (r.get("location") or {}).get("display_name", "") or "",
        "description": _clean(r.get("description", "")),
        "url": r.get("redirect_url", "") or "",
        "created": r.get("created", "") or "",
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        # Adzuna marks salaries it estimated itself; we must not treat those as disclosed pay.
        "salary_is_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "contract_time": r.get("contract_time"),
        "category": (r.get("category") or {}).get("label"),
    }


def fetch_adzuna(what: str, country: str, where: str = "", max_days_old: int = 30, pages: int = 2) -> dict:
    """Fetch up to `pages` pages (50 each). Returns postings, the total match count and warnings."""
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise JobsAPIError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set in the .env file.")

    postings, warnings, total = [], [], 0
    for page in range(1, pages + 1):
        params = {
            "app_id": app_id, "app_key": app_key, "results_per_page": PAGE_SIZE,
            "what": what, "max_days_old": max_days_old, "sort_by": "date",
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        try:
            data = _get(f"{BASE_URL}/{country}/search/{page}", params)
        except JobsAPIError as exc:
            if page == 1:
                raise
            warnings.append(f"page {page} failed, kept earlier pages: {exc}")
            break
        total = max(total, int(data.get("count", 0) or 0))
        results = data.get("results", [])
        postings.extend(_to_posting(r) for r in results)
        if len(results) < PAGE_SIZE:
            break
    return {"ok": True, "total_matches": total, "postings": postings, "warnings": warnings}


@tool
def search_jobs(what: str, country: str, where: str = "", max_days_old: int = 30, pages: int = 2) -> str:
    """Search real job postings on the Adzuna jobs API.

    Args:
        what: Job title or keywords to search for, e.g. "data analyst".
        country: Two-letter country code, e.g. "us", "in", "gb".
        where: City or state, e.g. "Bangalore". Empty string searches the whole country.
        max_days_old: Only return postings newer than this many days.
        pages: How many pages of 50 results to fetch (1 to 6).

    Returns a JSON string with ok, total_matches, postings and warnings (or ok=false and an error).
    """
    pages = max(1, min(int(pages), 6))
    try:
        return json.dumps(fetch_adzuna(what, country, where, int(max_days_old), pages))
    except JobsAPIError as exc:
        return json.dumps({"ok": False, "error": str(exc), "postings": [], "total_matches": 0})
