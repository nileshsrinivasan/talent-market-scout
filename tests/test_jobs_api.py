import json

import pytest
import requests

from scout import jobs_api


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body or {}, headers or {}, "x"

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "id"); monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(jobs_api.time, "sleep", lambda s: None)


def raw(i):
    return {"id": i, "title": "Data <strong>Analyst</strong>", "company": {"display_name": "Acme"},
            "location": {"display_name": "Pune"}, "description": "SQL", "created": "2026-12-01T00:00:00Z",
            "salary_min": 1, "salary_max": 2, "salary_is_predicted": "1"}


def test_retries_rate_limit_then_succeeds(monkeypatch):
    seq = iter([Resp(429, headers={"Retry-After": "1"}), requests.Timeout(), Resp(200, {"count": 7, "results": [raw(1)]})])

    def fake_get(*a, **k):
        r = next(seq)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(jobs_api.requests, "get", fake_get)
    out = json.loads(jobs_api.search_jobs.invoke({"what": "data analyst", "country": "in"}))
    assert out["ok"] and out["total_matches"] == 7
    p = out["postings"][0]
    assert p["title"] == "Data Analyst" and p["salary_is_predicted"] is True


def test_bad_credentials_fail_fast_without_retry(monkeypatch):
    calls = []
    monkeypatch.setattr(jobs_api.requests, "get", lambda *a, **k: calls.append(1) or Resp(401))
    out = json.loads(jobs_api.search_jobs.invoke({"what": "x", "country": "in"}))
    assert not out["ok"] and "credentials" in out["error"] and len(calls) == 1


def test_gives_up_after_repeated_failures(monkeypatch):
    monkeypatch.setattr(jobs_api.requests, "get", lambda *a, **k: Resp(503))
    out = json.loads(jobs_api.search_jobs.invoke({"what": "x", "country": "us"}))
    assert not out["ok"] and "Gave up" in out["error"]


def test_missing_keys_reported(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID")
    out = json.loads(jobs_api.search_jobs.invoke({"what": "x", "country": "us"}))
    assert not out["ok"] and "ADZUNA" in out["error"]
