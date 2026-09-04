"""Discover isolated OECD activity inputs for additional country drilldowns."""
from __future__ import annotations

import io
import json
import os
import time

import pandas as pd
import requests

from paths import CSV, JSON


OUTPUT_PATH = CSV / "country_indicator_extension.csv"
STATUS_PATH = JSON / "country_indicator_extension_status.json"
UA = {"User-Agent": "global-econ-nowcast/2.0 country drilldown research pipeline"}
BASE_COUNTRIES = {"AUS", "BRA", "CAN", "GBR", "IDN", "KOR", "MEX", "TUR", "ZAF"}
EXCLUDED_COUNTRIES = {"RUS": "True-vintage GDP ends in 2021 Q3."}


def _fetch_oecd_frame(series_id: str) -> pd.DataFrame:
    flow, key = series_id.split("/", 1)
    for attempt in range(5):
        response = requests.get(
            f"https://sdmx.oecd.org/public/rest/v1/data/{flow}/{key}",
            params={"startPeriod": "2000-01"},
            headers={**UA, "Accept": "text/csv"},
            timeout=90,
        )
        if response.status_code not in {429, 500, 502, 503, 504} or attempt == 4:
            break
        retry_after = response.headers.get("Retry-After")
        requested_delay = float(retry_after) if retry_after else 0.0
        delay = min(max(requested_delay, 2 ** attempt), 30.0)
        print(
            f"  [retry] OECD returned {response.status_code} for {series_id}; "
            f"retrying in {delay:g}s."
        )
        time.sleep(delay)
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    if not {"REF_AREA", "TIME_PERIOD", "OBS_VALUE"}.issubset(frame):
        raise RuntimeError(f"unexpected OECD response for {series_id}")
    return frame


def _series_from_frame(frame: pd.DataFrame, area: str, series_id: str) -> pd.Series:
    frame = frame.loc[frame["REF_AREA"].eq(area)].copy()
    if frame.empty:
        return pd.Series(dtype=float)
    index = pd.PeriodIndex(frame["TIME_PERIOD"], freq="M").to_timestamp()
    values = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    series = pd.Series(values.values, index=index, name=series_id).dropna().sort_index()
    if series.index.duplicated().any():
        raise RuntimeError(f"OECD CLI series is not unique by month: {series_id}")
    return series


def main() -> None:
    regional_catalog = json.loads((JSON / "regional_catalog.json").read_text())
    run_config = json.loads((JSON / "run_config.json").read_text())
    information_date = pd.Timestamp(
        os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"])
    ).normalize()
    targets = pd.read_csv(CSV / "residual_country_gdp_first_release.csv")
    candidates = sorted(
        set(targets["country_code"]) - BASE_COUNTRIES - set(EXCLUDED_COUNTRIES)
    )
    indicator_specs = regional_catalog["multi_indicator_blocks"]["indicators"]
    discovery_frames = {}
    for indicator, spec in indicator_specs.items():
        discovery_id = spec["series_template"].format(area="")
        discovery_frames[indicator] = _fetch_oecd_frame(discovery_id)
    rows = []
    coverage = {}
    for code in candidates:
        coverage[code] = {}
        for indicator, spec in indicator_specs.items():
            series_id = spec["series_template"].format(area=code)
            lag_days = int(spec["release_lag_days"])
            try:
                series = _series_from_frame(
                    discovery_frames[indicator], code, series_id
                ).loc[:information_date]
            except Exception as exc:
                coverage[code][indicator] = {
                    "status": "unavailable",
                    "series_id": series_id,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                continue
            if len(series) < 24:
                coverage[code][indicator] = {
                    "status": "insufficient_history",
                    "series_id": series_id,
                    "observations": int(len(series)),
                }
                continue
            for reference_month, value in series.items():
                rows.append({
                    "reference_month": reference_month,
                    "release_date": (
                        reference_month + pd.offsets.MonthEnd(0)
                        + pd.Timedelta(days=lag_days)
                    ),
                    "region": "country_extension",
                    "member": code,
                    "indicator": indicator,
                    "value": float(value),
                    "source": "oecd",
                    "series_id": series_id,
                    "frequency": "M",
                    "seasonal_adjustment": "calendar_and_seasonally_adjusted",
                    "transform": "provider_native_index_level",
                    "vintage_quality": "release_lag_reconstruction",
                })
            eligible = series.index[
                series.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days)
                <= information_date
            ]
            coverage[code][indicator] = {
                "status": "available",
                "series_id": series_id,
                "observations": int(len(series)),
                "first_reference_month": series.index.min().date().isoformat(),
                "last_reference_month": series.index.max().date().isoformat(),
                "last_release_gated_reference_month": (
                    eligible.max().date().isoformat() if len(eligible) else None
                ),
            }
    if not rows:
        raise RuntimeError("no additional country activity series passed discovery")
    panel = pd.DataFrame(rows).sort_values(["reference_month", "member"])
    panel.to_csv(OUTPUT_PATH, index=False)
    available = sorted(
        code for code, items in coverage.items()
        if any(item["status"] == "available" for item in items.values())
    )
    status = {
        "schema_version": "1.0",
        "information_date": information_date.date().isoformat(),
        "selection_use": "country_dashboard_drilldown_only",
        "source": "OECD production and retail activity",
        "release_lag_days": {
            indicator: int(spec["release_lag_days"])
            for indicator, spec in indicator_specs.items()
        },
        "vintage_quality": "release_lag_reconstruction",
        "candidate_countries": candidates,
        "available_countries": available,
        "unavailable_countries": sorted(set(candidates) - set(available)),
        "excluded_countries": EXCLUDED_COUNTRIES,
        "row_count": int(len(panel)),
        "coverage": coverage,
        "regional_aggregation_changed": False,
        "frozen_shadow_forecasts_changed": False,
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
