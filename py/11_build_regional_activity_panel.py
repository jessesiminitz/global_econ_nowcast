"""Build the release-aware regional CLI, industrial-production, and retail panel."""
from __future__ import annotations

import io
import json
import os

import pandas as pd
import requests

from paths import CSV, JSON


CATALOG_PATH = JSON / "regional_catalog.json"
CLI_PATH = CSV / "regional_indicator_panel.csv"
OUTPUT_PATH = CSV / "regional_activity_panel.csv"
STATUS_PATH = JSON / "regional_activity_panel_status.json"
UA = {"User-Agent": "global-econ-nowcast/2.0 regional activity research pipeline"}


def _fetch_oecd(series_id: str) -> pd.Series:
    flow, key = series_id.split("/", 1)
    response = requests.get(
        f"https://sdmx.oecd.org/public/rest/v1/data/{flow}/{key}",
        params={"startPeriod": "2000-01"},
        headers={**UA, "Accept": "text/csv"},
        timeout=90,
    )
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    if not {"TIME_PERIOD", "OBS_VALUE"}.issubset(frame):
        raise RuntimeError(f"unexpected OECD response for {series_id}")
    index = pd.PeriodIndex(frame["TIME_PERIOD"], freq="M").to_timestamp()
    values = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    series = pd.Series(values.values, index=index, name=series_id).dropna().sort_index()
    if series.index.duplicated().any():
        raise RuntimeError(f"OECD activity series is not unique by month: {series_id}")
    return series


def main() -> None:
    with CATALOG_PATH.open() as handle:
        catalog = json.load(handle)
    with (JSON / "run_config.json").open() as handle:
        run_config = json.load(handle)
    information_date = pd.Timestamp(
        os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"])
    )
    cli = pd.read_csv(CLI_PATH, parse_dates=["reference_month", "release_date"])
    panel = cli.rename(columns={"cli_level": "value"})
    panel["indicator"] = "cli"
    panel = panel[[
        "reference_month", "release_date", "region", "member", "indicator",
        "value", "source", "series_id", "frequency", "seasonal_adjustment",
        "transform", "vintage_quality",
    ]]

    spec = catalog["multi_indicator_blocks"]
    member_region = {
        member: region
        for region, members in spec["region_members"].items()
        for member in members
    }
    activity_rows = []
    coverage = {region: {} for region in spec["region_members"]}
    for indicator, indicator_spec in spec["indicators"].items():
        lag_days = int(indicator_spec["release_lag_days"])
        for member in indicator_spec["supported_members"]:
            region = member_region[member]
            series_id = indicator_spec["series_template"].format(area=member)
            series = _fetch_oecd(series_id).loc[:information_date]
            for reference, value in series.items():
                activity_rows.append({
                    "reference_month": reference,
                    "release_date": reference + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days),
                    "region": region,
                    "member": member,
                    "indicator": indicator,
                    "value": float(value),
                    "source": "oecd",
                    "series_id": series_id,
                    "frequency": "M",
                    "seasonal_adjustment": "calendar_and_seasonally_adjusted",
                    "transform": "provider_native_index_level",
                    "vintage_quality": spec["vintage_quality"],
                })
            eligible = series.index[
                series.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days)
                <= information_date
            ]
            item = coverage[region].setdefault(indicator, {
                "available_members": [],
                "missing_members": [],
                "last_release_gated_reference_month": None,
            })
            item["available_members"].append(member)
            if len(eligible):
                last = eligible.max().date().isoformat()
                current = item["last_release_gated_reference_month"]
                item["last_release_gated_reference_month"] = max(filter(None, [current, last]))
        supported = set(indicator_spec["supported_members"])
        for region, members in spec["region_members"].items():
            item = coverage[region].setdefault(indicator, {
                "available_members": [],
                "missing_members": [],
                "last_release_gated_reference_month": None,
            })
            item["missing_members"] = sorted(set(members) - supported)
            item["available_members"] = sorted(item["available_members"])

    activity = pd.DataFrame(activity_rows)
    combined = pd.concat([panel, activity], ignore_index=True).sort_values(
        ["reference_month", "region", "indicator", "member"]
    ).reset_index(drop=True)
    combined.to_csv(OUTPUT_PATH, index=False)
    status = {
        "schema_version": "1.0",
        "information_date": information_date.date().isoformat(),
        "row_count": int(len(combined)),
        "indicator_counts": combined.groupby("indicator").size().astype(int).to_dict(),
        "source": "OECD",
        "vintage_quality": spec["vintage_quality"],
        "coverage_rule": spec["coverage_rule"],
        "coverage": coverage,
    }
    with STATUS_PATH.open("w") as handle:
        json.dump(status, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
