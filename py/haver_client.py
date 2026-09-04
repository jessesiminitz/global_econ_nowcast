"""Direct client for Haver Analytics' HaverView REST API
(https://api.haverview.com), used by the networked refresh stages as a primary
data source for the global panel, GDP target, and governed country overrides.

Adapted from the same pattern already proven in a sibling project
(deindustrialization-dashboard/src/haver_loader.py) - a standalone pipeline
script shouldn't depend on an MCP server being connected in a live Claude
session, it should just make HTTP requests.

Auth: reads HAVER_API_KEY from the environment (via a .env file in the repo
root, git-ignored - never hardcoded in source).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://api.haverview.com"


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()
API_KEY = os.environ.get("HAVER_API_KEY")


def _headers() -> dict:
    if not API_KEY:
        raise RuntimeError("HAVER_API_KEY is not set - create a .env file in the repo root (see py/haver_client.py).")
    return {"X-API-Key": API_KEY}


def get_series(database: str, series: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.Series:
    """Fetch one series from Haver and return it as a pd.Series indexed by date.

    Raises on any HTTP error or if the response has no usable data points,
    consistent with fetch_fred_series()'s behavior in 01_build_panel_real.py
    (both are expected to be called inside a try/except by their callers).
    """
    resp = requests.get(
        f"{BASE_URL}/v4/database/{database}/series/{series}",
        headers=_headers(),
        params={"format": "data", "start_date": start_date, "end_date": end_date},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    points = data.get("dataPoints", [])
    if not points:
        raise RuntimeError(f"Haver returned no data points for {series}@{database}")

    df = pd.DataFrame(points)
    df["date"] = pd.to_datetime(df["date"])
    df["nSeriesData"] = pd.to_numeric(df["nSeriesData"], errors="coerce")
    s = df.set_index("date")["nSeriesData"].dropna()
    if s.empty:
        raise RuntimeError(f"Haver returned only null data points for {series}@{database}")
    return s.rename(series)


def list_databases() -> list[dict]:
    """Return databases visible to the configured Haver subscription."""
    resp = requests.get(f"{BASE_URL}/v4/database", headers=_headers(), timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        raise RuntimeError("unexpected Haver database-catalog response")
    return payload


def search_series(
    database: str,
    terms: Iterable[str],
    *,
    min_points: int = 0,
    limit: int = 100,
) -> list[dict]:
    """Search one subscribed Haver catalog by description and mnemonic.

    Haver's endpoint is cursor-paginated and does not expose server-side text
    search.  This helper walks the catalog, applies all case-insensitive terms,
    and returns bounded provider metadata.  It never fetches observations.
    """
    needles = [str(term).casefold() for term in terms if str(term).strip()]
    if not needles:
        raise ValueError("at least one non-empty catalog search term is required")
    url = f"{BASE_URL}/v4/database/{database}/series?per_page=1000"
    matches = []
    seen_urls = set()
    while url and url not in seen_urls:
        seen_urls.add(url)
        resp = requests.get(url, headers=_headers(), timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        for item in payload.get("data", []):
            text = f"{item.get('name', '')} {item.get('description', '')}".casefold()
            if all(term in text for term in needles) and int(item.get("dataPointCount") or 0) >= int(min_points):
                matches.append(item)
                if len(matches) >= int(limit):
                    return matches
        next_url = payload.get("links", {}).get("next")
        url = f"{BASE_URL}{next_url}" if next_url and next_url.startswith("/") else next_url
    return matches
