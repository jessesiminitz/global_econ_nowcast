"""Build governed regional GDP targets, PPP weights, and an AR(1) baseline.

This is the only networked regionalization stage.  It deliberately emits a
partial discovery artifact when a required region lacks a concept-compatible
target, but it never emits a bottom-up world aggregate from incomplete or
overlapping regions.
"""
from __future__ import annotations

import io
import json
import os

import pandas as pd
import requests

from paths import CSV, JSON
from regional_model import (
    REQUIRED_REGIONS,
    aggregate_regional_nowcasts,
    annualize_qoq_growth,
    build_grouped_ppp_weights,
    derive_residual_growth,
    quarterly_ppp_weights,
    regional_ar1_forecasts,
    regional_cli_bridge_forecasts,
    validate_regional_targets,
)


CATALOG_PATH = JSON / "regional_catalog.json"
TARGET_PATH = CSV / "regional_gdp_growth.csv"
ANNUAL_WEIGHT_PATH = CSV / "regional_ppp_weights_annual.csv"
QUARTERLY_WEIGHT_PATH = CSV / "regional_ppp_weights.csv"
BENCHMARK_PATH = CSV / "regional_benchmark_forecasts.csv"
BOTTOM_UP_PATH = CSV / "regional_bottom_up_forecasts.csv"
COMPARISON_PATH = CSV / "regional_comparison.csv"
INDICATOR_PANEL_PATH = CSV / "regional_indicator_panel.csv"
CLI_FORECAST_PATH = CSV / "regional_cli_bridge_forecasts.csv"
CLI_BOTTOM_UP_PATH = CSV / "regional_cli_bottom_up_forecasts.csv"
CLI_CANDIDATE_COMPARISON_PATH = CSV / "regional_candidate_comparison.csv"
STATUS_PATH = JSON / "regional_model_status.json"
START_DATE = "2000-01-01"
UA = {"User-Agent": "global-econ-nowcast/2.0 regional research pipeline"}


def _fetch_fred(series_id: str) -> pd.Series:
    api_key = os.environ.get("FRED_API_KEY")
    if api_key:
        response = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": START_DATE,
            },
            headers=UA,
            timeout=60,
        )
        response.raise_for_status()
        frame = pd.DataFrame(response.json().get("observations", []))
        if frame.empty:
            raise RuntimeError(f"FRED returned no observations for {series_id}")
        index = pd.to_datetime(frame["date"])
        values = pd.to_numeric(frame["value"], errors="coerce")
    else:
        response = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv",
            params={"id": series_id, "cosd": START_DATE},
            headers=UA,
            timeout=60,
        )
        response.raise_for_status()
        frame = pd.read_csv(io.StringIO(response.text))
        index = pd.to_datetime(frame.iloc[:, 0])
        values = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    return pd.Series(values.values, index=index, name=series_id).dropna().sort_index()


def _fetch_imf(series_id: str) -> pd.Series:
    prefix = "IMF.STA,QGDP_WCA,4.0.0/"
    if not series_id.startswith(prefix):
        raise ValueError(f"unsupported IMF regional target identifier: {series_id}")
    key = series_id[len(prefix):]
    response = requests.get(
        f"https://api.imf.org/external/sdmx/3.0/data/dataflow/IMF.STA/QGDP_WCA/4.0.0/{key}",
        params={"labels": "id", "c[TIME_PERIOD]": f"ge:{START_DATE[:4]}"},
        headers={**UA, "Accept": "application/vnd.sdmx.data+csv;labels=id"},
        timeout=90,
    )
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    time_col = next((column for column in frame if "TIME_PERIOD" in column.upper()), None)
    value_col = next((column for column in frame if "OBS_VALUE" in column.upper()), None)
    if time_col is None or value_col is None:
        raise RuntimeError(f"unexpected IMF QGDP response for {series_id}")
    index = pd.PeriodIndex(frame[time_col].astype(str).str.replace("-", "", regex=False), freq="Q").to_timestamp()
    values = pd.to_numeric(frame[value_col], errors="coerce")
    series = pd.Series(values.values, index=index, name=series_id).dropna().sort_index()
    if series.index.duplicated().any():
        raise RuntimeError(f"IMF target is not unique by quarter: {series_id}")
    return series


def _fetch_oecd(series_id: str) -> pd.Series:
    if "/" not in series_id or not series_id.startswith("OECD."):
        raise ValueError(f"unsupported OECD regional target identifier: {series_id}")
    flow, key = series_id.split("/", 1)
    frequency = "M" if ".M." in key else "Q"
    response = requests.get(
        f"https://sdmx.oecd.org/public/rest/v1/data/{flow}/{key}",
        params={"startPeriod": "2000-01" if frequency == "M" else "2000-Q1"},
        headers={**UA, "Accept": "text/csv"},
        timeout=90,
    )
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    if not {"TIME_PERIOD", "OBS_VALUE"}.issubset(frame):
        raise RuntimeError(f"unexpected OECD response for {series_id}")
    index = pd.PeriodIndex(frame["TIME_PERIOD"], freq=frequency).to_timestamp()
    values = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    series = pd.Series(values.values, index=index, name=series_id).dropna().sort_index()
    if series.index.duplicated().any():
        raise RuntimeError(f"OECD target is not unique by quarter: {series_id}")
    return series


def _level_to_saar(level: pd.Series) -> pd.Series:
    quarterly = pd.to_numeric(level, errors="coerce").dropna().sort_index()
    quarterly.index = quarterly.index.to_period("Q").to_timestamp()
    quarterly = quarterly[~quarterly.index.duplicated(keep="last")]
    if (quarterly <= 0).any():
        raise ValueError("regional real-GDP levels and indexes must be positive")
    return (((quarterly / quarterly.shift(1)) ** 4 - 1) * 100).dropna()


def _target_growth(target: dict, information_date: pd.Timestamp) -> pd.Series:
    source, series_id = target["source"], target["series_id"]
    fetchers = {"fred": _fetch_fred, "imf": _fetch_imf, "oecd": _fetch_oecd}
    if source not in fetchers:
        raise ValueError(f"unsupported regional target source: {source}")
    raw = fetchers[source](series_id)
    if target["transform"] == "level_to_qoq_saar":
        growth = _level_to_saar(raw)
    elif target["transform"] == "qoq_rate_to_saar":
        growth = annualize_qoq_growth(raw)
    else:
        raise ValueError(f"unsupported regional target transform: {target['transform']}")
    growth.index = growth.index.to_period("Q").to_timestamp()
    return growth.loc[:information_date].sort_index()


def _fetch_world_bank(country_code: str, indicator: str) -> pd.Series:
    response = requests.get(
        f"https://api.worldbank.org/v2/country/{country_code}/indicator/{indicator}",
        params={"format": "json", "per_page": 20000},
        headers=UA,
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
    values = {
        int(row["date"]): float(row["value"])
        for row in rows
        if row.get("value") is not None and str(row.get("date", "")).isdigit()
    }
    if not values:
        raise RuntimeError(f"World Bank returned no observations for {country_code}:{indicator}")
    return pd.Series(values, name=country_code, dtype=float).sort_index()


def _build_targets(
    catalog: dict,
    information_date: pd.Timestamp,
    quarterly_weights: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    growth_by_region = {}
    source_report = {}
    for region, region_spec in catalog["regions"].items():
        target = region_spec["target"]
        if target["source"] == "derived":
            continue
        growth = _target_growth(target, information_date)
        if growth.empty:
            raise RuntimeError(f"{region}: no target observations available by {information_date.date()}")
        growth_by_region[region] = growth
        source_report[region] = {
            "status": target["status"],
            "source": target["source"],
            "series_id": target["series_id"],
            "aggregation_eligible": bool(target.get("aggregation_eligible", True)),
            "first_quarter": growth.index.min().date().isoformat(),
            "last_quarter": growth.index.max().date().isoformat(),
            "observation_count": int(len(growth)),
        }

    aggregate_growth = {
        name: _target_growth(spec, information_date)
        for name, spec in catalog["regional_aggregates"].items()
    }
    weights = quarterly_weights.pivot(index="target_quarter", columns="region", values="ppp_weight")
    weights.index = pd.to_datetime(weights.index)
    for region, region_spec in catalog["regions"].items():
        target = region_spec["target"]
        if target["source"] != "derived":
            continue
        components = target["components"]
        missing_components = set(components) - set(growth_by_region)
        if missing_components:
            raise RuntimeError(f"{region}: residual components unavailable: {sorted(missing_components)}")
        component_growth = pd.concat(
            [growth_by_region[name].rename(name) for name in components], axis=1, join="inner"
        )
        aggregate_regions = components + [region]
        growth = derive_residual_growth(
            aggregate_growth[target["aggregate"]],
            component_growth,
            weights[components],
            weights[aggregate_regions].sum(axis=1),
            weights[region],
        ).loc[:information_date]
        growth_by_region[region] = growth
        source_report[region] = {
            "status": target["status"],
            "source": target["source"],
            "series_id": target["series_id"],
            "aggregate_input": target["aggregate"],
            "components_removed": components,
            "aggregation_eligible": bool(target.get("aggregation_eligible", True)),
            "first_quarter": growth.index.min().date().isoformat(),
            "last_quarter": growth.index.max().date().isoformat(),
            "observation_count": int(len(growth)),
            "caveat": target.get("caveat"),
        }

    rows = []
    for region, growth in growth_by_region.items():
        target = catalog["regions"][region]["target"]
        for quarter, value in growth.items():
            rows.append({
                "target_quarter": quarter,
                "region": region,
                "gdp_growth_saar": float(value),
                "source": target["source"],
                "series_id": target["series_id"],
                "seasonal_adjustment": "SAAR",
                "unit": "annualized_qoq_growth_percent",
                "transform": target["transform"],
                "vintage_quality": "latest_vintage",
            })
    frame = pd.DataFrame(rows).sort_values(["target_quarter", "region"]).reset_index(drop=True)
    return frame, source_report


def _build_weights(catalog: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    weight_spec = catalog["ppp_weights"]
    indicator = weight_spec["indicator"]
    components = {
        name: _fetch_world_bank(code, indicator)
        for name, code in weight_spec["components"].items()
    }
    component_frame = pd.concat(components.values(), axis=1, join="inner")
    component_frame.columns = list(components)
    component_frame = component_frame.loc[component_frame.index >= 2000]
    annual = build_grouped_ppp_weights(component_frame)
    annual["source"] = "World Bank"
    annual["indicator"] = indicator
    annual["classification_note"] = weight_spec["classification"]
    report = {
        "source": "worldbank",
        "indicator": indicator,
        "first_weight_year": int(annual["weight_year"].min()),
        "last_weight_year": int(annual["weight_year"].max()),
        "vintage_quality": "latest_vintage",
        "classification": weight_spec["classification"],
    }
    return component_frame, annual, report


def _build_comparison(
    bottom_up: pd.DataFrame,
    regional_forecasts: pd.DataFrame,
    quarterly_weights: pd.DataFrame,
) -> pd.DataFrame:
    with (JSON / "decomposition_export.json").open() as handle:
        top_down_bundle = json.load(handle)
    top_down_rows = [row for row in top_down_bundle["records"] if row.get("is_forecast")]
    top_down = pd.DataFrame({
        "target_quarter": pd.to_datetime([row["q"] for row in top_down_rows]),
        "top_down_prediction": [row["fitted"] for row in top_down_rows],
        "top_down_lower_80": [row.get("lower_80") for row in top_down_rows],
        "top_down_upper_80": [row.get("upper_80") for row in top_down_rows],
        "top_down_model_id": [row.get("model_id", top_down_bundle["model_id"]) for row in top_down_rows],
        "estimate_type": [row.get("estimate_type") for row in top_down_rows],
    })
    regional = bottom_up.rename(columns={
        "prediction": "bottom_up_prediction",
        "lower_80": "bottom_up_lower_80",
        "upper_80": "bottom_up_upper_80",
        "model_id": "bottom_up_model_id",
    })
    comparison = top_down.merge(regional, on="target_quarter", how="inner", validate="one_to_one")
    if comparison.empty:
        raise RuntimeError("top-down and bottom-up forecasts have no common target quarters")
    comparison["signed_difference"] = comparison["top_down_prediction"] - comparison["bottom_up_prediction"]
    comparison["architecture_disagreement"] = comparison["signed_difference"].abs()
    contribution = regional_forecasts.merge(
        quarterly_weights[["target_quarter", "region", "ppp_weight"]],
        on=["target_quarter", "region"],
        how="inner",
        validate="one_to_one",
    )
    contribution["contribution"] = contribution["prediction"] * contribution["ppp_weight"]
    wide = contribution.pivot(index="target_quarter", columns="region", values="contribution")
    wide = wide.rename(columns={region: f"{region}_contribution" for region in wide.columns}).reset_index()
    comparison = comparison.merge(wide, on="target_quarter", how="left", validate="one_to_one")
    return comparison.sort_values("target_quarter").reset_index(drop=True)


def _build_indicator_panel(catalog: dict, information_date: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    spec = catalog["indicator_blocks"]
    lag_days = int(spec["release_lag_days"])
    areas = sorted({area for members in spec["region_members"].values() for area in members})
    fetched = {
        area: _fetch_oecd(spec["series_template"].format(area=area)).loc[:information_date]
        for area in areas
    }
    rows = []
    coverage = {}
    for region, members in spec["region_members"].items():
        for member in members:
            series_id = spec["series_template"].format(area=member)
            for reference, value in fetched[member].items():
                release_date = reference + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days)
                rows.append({
                    "reference_month": reference,
                    "release_date": release_date,
                    "region": region,
                    "member": member,
                    "cli_level": float(value),
                    "source": spec["source"],
                    "series_id": series_id,
                    "frequency": spec["frequency"],
                    "seasonal_adjustment": spec["seasonal_adjustment"],
                    "transform": "amplitude_adjusted_level",
                    "vintage_quality": spec["vintage_quality"],
                })
        available = []
        for member in members:
            series = fetched[member]
            release_dates = series.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days)
            eligible = series.index[release_dates <= information_date]
            if len(eligible):
                available.append(eligible.max())
        coverage[region] = {
            "members": members,
            "member_count": len(members),
            "last_release_gated_reference_month": max(available).date().isoformat() if available else None,
        }
    frame = pd.DataFrame(rows).sort_values(["reference_month", "region", "member"]).reset_index(drop=True)
    return frame, coverage


def main() -> None:
    with CATALOG_PATH.open() as handle:
        catalog = json.load(handle)
    with (JSON / "run_config.json").open() as handle:
        run_config = json.load(handle)
    information_date = pd.Timestamp(os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"]))

    _components, annual_weights, weight_report = _build_weights(catalog)
    annual_weights.to_csv(ANNUAL_WEIGHT_PATH, index=False)
    forecast_quarters = pd.date_range(information_date.to_period("Q").start_time, periods=4, freq="QS")
    target_quarters = pd.date_range("2005-01-01", forecast_quarters[-1], freq="QS")
    quarterly_weights = quarterly_ppp_weights(annual_weights, target_quarters, lag_years=2)
    quarterly_weights.to_csv(QUARTERLY_WEIGHT_PATH, index=False)

    targets, target_sources = _build_targets(catalog, information_date, quarterly_weights)
    target_validation = validate_regional_targets(targets, require_complete=False)
    targets.to_csv(TARGET_PATH, index=False)

    benchmarks = regional_ar1_forecasts(targets, forecast_quarters)
    benchmarks.to_csv(BENCHMARK_PATH, index=False)

    indicator_panel, indicator_coverage = _build_indicator_panel(catalog, information_date)
    indicator_panel.to_csv(INDICATOR_PANEL_PATH, index=False)
    cli_forecasts = regional_cli_bridge_forecasts(
        targets, indicator_panel, forecast_quarters, information_date
    )
    cli_forecasts.to_csv(CLI_FORECAST_PATH, index=False)
    cli_bottom_up = aggregate_regional_nowcasts(
        cli_forecasts,
        quarterly_weights,
        model_id="regional_cli_bridge_ppp_v1",
    )
    cli_bottom_up.to_csv(CLI_BOTTOM_UP_PATH, index=False)
    candidate_comparison = benchmarks[["target_quarter", "region", "prediction"]].merge(
        cli_forecasts[["target_quarter", "region", "prediction"]],
        on=["target_quarter", "region"],
        suffixes=("_ar1", "_cli_bridge"),
        validate="one_to_one",
    )
    candidate_comparison["candidate_minus_ar1"] = (
        candidate_comparison["prediction_cli_bridge"] - candidate_comparison["prediction_ar1"]
    )
    candidate_comparison.to_csv(CLI_CANDIDATE_COMPARISON_PATH, index=False)

    complete = target_validation["complete"]
    incompatible_regions = sorted(
        region
        for region, region_spec in catalog["regions"].items()
        if not region_spec["target"].get("aggregation_eligible", False)
    )
    aggregation_eligible = complete and not incompatible_regions
    bottom_up = pd.DataFrame()
    comparison = pd.DataFrame()
    if aggregation_eligible:
        bottom_up = aggregate_regional_nowcasts(benchmarks, quarterly_weights)
        bottom_up.to_csv(BOTTOM_UP_PATH, index=False)
        comparison = _build_comparison(bottom_up, benchmarks, quarterly_weights)
        comparison.to_csv(COMPARISON_PATH, index=False)
    blockers = list(catalog["publication_blockers"])
    status = {
        "schema_version": "2.0",
        "created_at": f"{information_date.date().isoformat()}T00:00:00+00:00",
        "information_date": information_date.date().isoformat(),
        "model_id": catalog["model_id"],
        "data_status": "complete" if complete else "partial",
        "aggregation_eligible": bool(aggregation_eligible),
        "aggregation_incompatible_regions": incompatible_regions,
        "bottom_up_forecast_emitted": bool(len(bottom_up)),
        "bottom_up_forecast_rows": int(len(bottom_up)),
        "comparison_rows": int(len(comparison)),
        "target_validation": target_validation,
        "target_sources": target_sources,
        "ppp_weights": weight_report,
        "regional_ar1_benchmark_rows": int(len(benchmarks)),
        "regional_indicator_candidate": {
            "model_id": catalog["indicator_blocks"]["candidate_model_id"],
            "promoted": False,
            "reason": "matched-origin regional backtest is not yet complete",
            "forecast_rows": int(len(cli_forecasts)),
            "bottom_up_rows": int(len(cli_bottom_up)),
            "indicator_rows": int(len(indicator_panel)),
            "release_lag_days": int(catalog["indicator_blocks"]["release_lag_days"]),
            "vintage_quality": catalog["indicator_blocks"]["vintage_quality"],
            "coverage": indicator_coverage,
        },
        "publication_blockers": blockers,
        "note": "The bottom-up estimate is a target-only AR(1) development benchmark; residual regional targets and latest-vintage PPP weights prevent production use.",
    }
    with STATUS_PATH.open("w") as handle:
        json.dump(status, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
