"""Build the release-aware regional CLI, industrial-production, and retail panel."""
from __future__ import annotations

import io
import json
import os
import time

import pandas as pd
import requests

import haver_client
from paths import CSV, JSON


CATALOG_PATH = JSON / "regional_catalog.json"
CLI_PATH = CSV / "regional_indicator_panel.csv"
OUTPUT_PATH = CSV / "regional_activity_panel.csv"
STATUS_PATH = JSON / "regional_activity_panel_status.json"
UA = {"User-Agent": "global-econ-nowcast/2.0 regional activity research pipeline"}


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
        raise RuntimeError(f"OECD returned no observations for {series_id}")
    index = pd.PeriodIndex(frame["TIME_PERIOD"], freq="M").to_timestamp()
    values = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    series = pd.Series(values.values, index=index, name=series_id).dropna().sort_index()
    if series.index.duplicated().any():
        raise RuntimeError(f"OECD activity series is not unique by month: {series_id}")
    return series


def _monthly_haver_series(database: str, series_id: str, information_date: pd.Timestamp) -> pd.Series:
    """Fetch one Haver series and normalize its observations to month starts."""
    raw = haver_client.get_series(
        database,
        series_id,
        start_date="2000-01-01",
        end_date=information_date.date().isoformat(),
    )
    monthly = raw.groupby(raw.index.to_period("M")).last()
    monthly.index = monthly.index.to_timestamp()
    monthly = pd.to_numeric(monthly, errors="coerce").dropna().sort_index()
    if monthly.empty:
        raise RuntimeError(f"Haver returned no monthly observations for {series_id}@{database}")
    if monthly.index.duplicated().any():
        raise RuntimeError(f"Haver activity series is not unique by month: {series_id}@{database}")
    return monthly.rename(series_id)


def _haver_override_series(
    override: dict, information_date: pd.Timestamp
) -> tuple[pd.Series, str]:
    """Build one explicitly governed Haver country override."""
    database = override["database"]
    series_id = override["series_id"]
    transform = override["transform"]
    series = _monthly_haver_series(database, series_id, information_date)
    provider_ids = [series_id]
    if transform == "sa_nominal_retail_deflated_by_sa_cpi":
        deflator_id = override["deflator_series_id"]
        deflator = _monthly_haver_series(database, deflator_id, information_date)
        inputs = pd.concat(
            [series.rename("nominal_retail"), deflator.rename("cpi")],
            axis=1,
            join="inner",
        ).dropna()
        if inputs.empty or (inputs["cpi"] <= 0).any():
            raise RuntimeError(
                f"invalid Haver retail deflation inputs: {series_id}/{deflator_id}@{database}"
            )
        series = (100.0 * inputs["nominal_retail"] / inputs["cpi"]).rename(series_id)
        provider_ids.append(deflator_id)
    elif transform != "provider_native_index_level":
        raise ValueError(f"unsupported Haver activity transform: {transform}")
    return series, f"{'/'.join(provider_ids)}@{database}"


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
        overrides = indicator_spec.get("member_overrides", {})
        oecd_members = [
            member for member in indicator_spec["supported_members"]
            if member not in overrides
        ]
        discovery_id = indicator_spec["series_template"].format(area="")
        discovery_frame = _fetch_oecd_frame(discovery_id) if oecd_members else None
        for member in oecd_members:
            lag_days = int(indicator_spec["release_lag_days"])
            region = member_region[member]
            series_id = indicator_spec["series_template"].format(area=member)
            series = _series_from_frame(discovery_frame, member, series_id).loc[:information_date]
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
        for member, override in overrides.items():
            if member not in indicator_spec["supported_members"]:
                raise ValueError(
                    f"{indicator}: Haver override member {member} is not declared supported"
                )
            region = member_region[member]
            lag_days = int(override.get("release_lag_days", indicator_spec["release_lag_days"]))
            series, series_id = _haver_override_series(override, information_date)
            for reference, value in series.items():
                activity_rows.append({
                    "reference_month": reference,
                    "release_date": reference + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days),
                    "region": region,
                    "member": member,
                    "indicator": indicator,
                    "value": float(value),
                    "source": "haver",
                    "series_id": series_id,
                    "frequency": "M",
                    "seasonal_adjustment": override["seasonal_adjustment"],
                    "transform": override["transform"],
                    "vintage_quality": override.get("vintage_quality", spec["vintage_quality"]),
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
            item["member_sources"] = sorted(set(item.get("member_sources", [])) | {"haver"})
            item["provider_series_ids"] = sorted(
                set(item.get("provider_series_ids", [])) | {series_id}
            )
            item["last_provider_reference_month"] = series.index.max().date().isoformat()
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
        "source": "OECD and Haver",
        "sources": sorted(combined["source"].str.lower().unique().tolist()),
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
