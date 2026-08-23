"""Reproducibly build the self-contained governed HTML dashboard and PDF."""
from __future__ import annotations

import argparse
import json
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from paths import CSV, JSON, ROOT
from regional_model import regional_ar1_forecasts


HTML_PATH = ROOT / "html" / "dashboard.html"
TEMPLATE_PATH = ROOT / "html" / "dashboard_template.html"
PDF_PATH = ROOT / "pdf" / "global_gdp_nowcast.pdf"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
REGIONS = [
    "united_states", "euro_area", "china", "india", "japan",
    "other_advanced", "other_emerging",
]


# The reader-facing HTML lives in dashboard_template.html so the generated
# dashboard and its layout have one maintainable source of truth.


class _ExternalReferenceFinder(HTMLParser):
    """Collect resource references that would break a single-file dashboard."""

    def __init__(self) -> None:
        super().__init__()
        self.references = []

    def handle_starttag(self, tag: str, attrs) -> None:
        for key, value in attrs:
            if key in {"src", "href", "data", "poster"} and value:
                self.references.append((tag, key, value))


def validate_self_contained_html(html: str) -> None:
    """Fail the build if the deliverable depends on another file or network call."""
    finder = _ExternalReferenceFinder()
    finder.feed(html)
    forbidden_text = ["url(", "fetch(", "XMLHttpRequest", "file://", "/Volumes/"]
    violations = [
        *(f"{tag}[{key}]={value}" for tag, key, value in finder.references),
        *(marker for marker in forbidden_text if marker.lower() in html.lower()),
    ]
    placeholders = [
        marker for marker in ["__BUNDLE__", "__SUMMARY__", "__REGISTRY__", "__REGIONAL__"]
        if marker in html
    ]
    if violations or placeholders:
        details = ", ".join([*violations, *placeholders])
        raise RuntimeError(f"dashboard is not self-contained: {details}")


def build_regional_history(*, use_activity_candidate: bool = False) -> pd.DataFrame:
    """Build a complete historical/forecast PPP contribution panel."""
    targets = pd.read_csv(CSV / "regional_gdp_growth.csv", parse_dates=["target_quarter"])
    weights = pd.read_csv(CSV / "regional_ppp_weights.csv", parse_dates=["target_quarter"])
    forecast_name = (
        "regional_activity_forecasts.csv"
        if use_activity_candidate else "regional_benchmark_forecasts.csv"
    )
    forecasts = pd.read_csv(CSV / forecast_name, parse_dates=["target_quarter"])

    def contribution_panel(values: pd.DataFrame, value_column: str, is_forecast: bool) -> pd.DataFrame:
        merged = values[["target_quarter", "region", value_column]].merge(
            weights[["target_quarter", "region", "ppp_weight"]],
            on=["target_quarter", "region"],
            how="inner",
            validate="one_to_one",
        )
        complete = merged.groupby("target_quarter")["region"].agg(lambda value: set(value) == set(REGIONS))
        merged = merged[merged["target_quarter"].isin(complete[complete].index)].copy()
        merged["contribution"] = merged[value_column] * merged["ppp_weight"]
        wide = merged.pivot(index="target_quarter", columns="region", values="contribution")
        wide = wide.reindex(columns=REGIONS)
        wide["regional_ppp"] = wide.sum(axis=1)
        wide["is_forecast"] = is_forecast
        forecast_type = (
            "regional_multi_indicator_forecast" if use_activity_candidate
            else "regional_ar1_forecast"
        )
        wide["estimate_type"] = forecast_type if is_forecast else "regional_component_history"
        return wide.reset_index()

    history = contribution_panel(targets, "gdp_growth_saar", False)
    first_forecast = forecasts["target_quarter"].min()
    missing_bridge_quarters = pd.date_range(
        history["target_quarter"].max() + pd.DateOffset(months=3),
        first_forecast - pd.DateOffset(months=3),
        freq="QS",
    )
    if len(missing_bridge_quarters):
        bridge = regional_ar1_forecasts(targets, missing_bridge_quarters)
        forecasts = pd.concat([bridge, forecasts], ignore_index=True)
    forecast = contribution_panel(forecasts, "prediction", True)
    if len(missing_bridge_quarters):
        forecast.loc[
            forecast["target_quarter"].isin(missing_bridge_quarters), "estimate_type"
        ] = "regional_ragged_edge_bridge"
    result = pd.concat([history, forecast], ignore_index=True).sort_values("target_quarter")
    if result.duplicated("target_quarter").any():
        raise RuntimeError("regional history contains duplicate quarters")
    if not result[REGIONS].sum(axis=1).sub(result["regional_ppp"]).abs().lt(1e-10).all():
        raise RuntimeError("regional contributions do not reconcile to the PPP aggregate")
    result["q"] = result.pop("target_quarter").dt.strftime("%Y-%m")
    return result


def build_geography_detail(selected_model_id: str) -> dict:
    """Build selectable regional histories and exact predictive attributions."""
    targets = pd.read_csv(CSV / "regional_gdp_growth.csv", parse_dates=["target_quarter"])
    backtest = pd.read_csv(
        CSV / "regional_activity_backtest.csv",
        parse_dates=["target_quarter", "information_date", "indicator_last_month",
                     "indicator_release_date"],
    )
    backtest = backtest[backtest["candidate_model_id"] == selected_model_id].copy()
    forecasts = pd.read_csv(
        CSV / "regional_activity_forecasts.csv",
        parse_dates=["target_quarter", "indicator_last_month", "indicator_release_date"],
    )
    forecasts = forecasts[forecasts["model_id"] == selected_model_id].copy()
    attribution_columns = [
        "attr_ar1_baseline", "attr_ridge_intercept", "attr_lagged_gdp",
        "attr_cli_gap", "attr_cli_delta", "attr_industrial_production",
        "attr_retail_activity", "attr_financial_conditions", "attr_clip_adjustment",
    ]
    for frame in (backtest, forecasts):
        for column in attribution_columns:
            if column not in frame:
                frame[column] = 0.0
    historical = backtest[[
        "target_quarter", "region", "actual", "prediction_candidate",
        "information_date", "indicator_last_month", "indicator_release_date",
        "indicator_types", *attribution_columns,
    ]].rename(columns={"prediction_candidate": "nowcast"})
    historical["estimate_type"] = "matched_origin_nowcast"
    historical["is_forecast"] = False

    forecast_rows = forecasts[[
        "target_quarter", "region", "prediction", "indicator_last_month",
        "indicator_release_date", "indicator_types", *attribution_columns,
    ]].rename(columns={"prediction": "nowcast"})
    forecast_rows = forecast_rows.merge(
        targets[["target_quarter", "region", "gdp_growth_saar"]].rename(
            columns={"gdp_growth_saar": "actual"}
        ),
        on=["target_quarter", "region"], how="left", validate="one_to_one",
    )
    forecast_rows["information_date"] = pd.Timestamp(
        json.loads((JSON / "run_config.json").read_text())["information_date"]
    )
    forecast_rows["estimate_type"] = "current_forecast"
    forecast_rows["is_forecast"] = True

    # Retain newly observed target quarters between the matched-origin history
    # and the current forecast even when no comparable frozen nowcast exists.
    latest_backtest = historical.groupby("region")["target_quarter"].max()
    interim = targets[targets["target_quarter"] >= pd.Timestamp("2021-01-01")][
        ["target_quarter", "region", "gdp_growth_saar"]
    ].rename(columns={"gdp_growth_saar": "actual"})
    interim = interim[
        interim.apply(lambda row: row["target_quarter"] > latest_backtest[row["region"]], axis=1)
        & ~interim.set_index(["target_quarter", "region"]).index.isin(
            forecast_rows.set_index(["target_quarter", "region"]).index
        )
    ].copy()
    interim["nowcast"] = float("nan")
    interim["information_date"] = pd.NaT
    interim["indicator_last_month"] = pd.NaT
    interim["indicator_release_date"] = pd.NaT
    interim["indicator_types"] = ""
    interim["estimate_type"] = "latest_actual_only"
    interim["is_forecast"] = False
    for column in attribution_columns:
        interim[column] = float("nan")

    detail = pd.concat([historical, interim, forecast_rows], ignore_index=True)
    detail = detail.sort_values(["region", "target_quarter"]).reset_index(drop=True)
    attributed = detail[detail[attribution_columns].notna().any(axis=1)]
    if not attributed[attribution_columns].sum(axis=1).sub(attributed["nowcast"]).abs().lt(1e-9).all():
        raise RuntimeError("regional predictive attributions do not reconcile")
    detail["q"] = detail.pop("target_quarter").dt.strftime("%Y-%m")
    for column in ["information_date", "indicator_last_month", "indicator_release_date"]:
        detail[column] = pd.to_datetime(detail[column]).dt.strftime("%Y-%m-%d")

    panel = pd.read_csv(
        CSV / "regional_activity_panel.csv",
        parse_dates=["reference_month", "release_date"],
    )
    extension_path = CSV / "country_indicator_extension.csv"
    if extension_path.exists():
        extension = pd.read_csv(
            extension_path, parse_dates=["reference_month", "release_date"]
        )
        panel = pd.concat([panel, extension], ignore_index=True)
    target_descriptions = {
        "united_states": "United States real GDP",
        "euro_area": "Euro-area real GDP (EA20)",
        "china": "China real GDP",
        "india": "India real GDP",
        "japan": "Japan real GDP",
        "other_advanced": "PPP-weighted OECD residual excluding the United States, euro area, and Japan",
        "other_emerging": "PPP-weighted world residual excluding the OECD, China, and India",
    }
    indicator_descriptions = {
        "cli": "OECD composite leading indicator: level gap from 100 and quarterly change",
        "industrial_production": "Seasonally adjusted industrial-production growth signal",
        "retail_activity": "Seasonally adjusted retail-activity growth signal",
    }
    metadata = {}
    for region in REGIONS:
        target_rows = targets[targets["region"] == region]
        region_panel = panel[panel["region"] == region]
        indicators = []
        for indicator, group in region_panel.groupby("indicator", sort=True):
            indicators.append({
                "indicator": indicator,
                "description": indicator_descriptions[indicator],
                "sources": sorted(group["source"].dropna().unique().tolist()),
                "series_count": int(group["series_id"].nunique()),
                "members": sorted(group["member"].dropna().unique().tolist()),
                "last_reference_month": group["reference_month"].max().strftime("%Y-%m-%d"),
                "last_release_date": group["release_date"].max().strftime("%Y-%m-%d"),
                "vintage_quality": ", ".join(sorted(group["vintage_quality"].dropna().unique())),
            })
        metadata[region] = {
            "target_description": target_descriptions[region],
            "target_sources": sorted(target_rows["source"].dropna().unique().tolist()),
            "target_series_ids": sorted(target_rows["series_id"].dropna().unique().tolist()),
            "target_vintage_quality": ", ".join(
                sorted(target_rows["vintage_quality"].dropna().unique())
            ),
            "indicators": indicators,
        }
    attribution_metadata = {
        "attr_ar1_baseline": "AR(1) persistence baseline",
        "attr_ridge_intercept": "Shrunk model intercept",
        "attr_lagged_gdp": "Lagged GDP signal",
        "attr_cli_gap": "CLI level gap",
        "attr_cli_delta": "CLI quarterly change",
        "attr_industrial_production": "Industrial production",
        "attr_retail_activity": "Retail activity",
        "attr_financial_conditions": "Financial conditions",
        "attr_clip_adjustment": "Forecast clipping safeguard",
    }
    return {
        "model_id": selected_model_id,
        "keys": REGIONS,
        "labels": {},
        "records": json.loads(detail.to_json(orient="records")),
        "metadata": metadata,
        "attribution_metadata": attribution_metadata,
    }


def add_country_geography_detail(detail: dict) -> dict:
    """Append development country drilldowns without changing regional outputs."""
    status = json.loads((JSON / "country_activity_status.json").read_text())
    backtest = pd.read_csv(
        CSV / "country_activity_backtest.csv",
        parse_dates=["target_quarter", "information_date", "indicator_last_month",
                     "indicator_release_date"],
    )
    forecasts = pd.read_csv(
        CSV / "country_activity_forecasts.csv",
        parse_dates=["target_quarter", "information_date", "indicator_last_month",
                     "indicator_release_date"],
    )
    targets = pd.read_csv(
        CSV / "residual_country_gdp_first_release.csv",
        parse_dates=["target_quarter", "release_date"],
    )
    panel = pd.read_csv(
        CSV / "regional_activity_panel.csv",
        parse_dates=["reference_month", "release_date"],
    )
    attribution_columns = list(detail["attribution_metadata"])
    for frame in (backtest, forecasts):
        for column in attribution_columns:
            if column not in frame:
                frame[column] = 0.0
    comparison_by_country = {
        item["country_code"]: item for item in status["comparisons"]
    }
    descriptions = {
        "cli": "OECD composite leading indicator: level gap from 100 and quarterly change",
        "industrial_production": "Seasonally adjusted industrial-production growth signal",
        "retail_activity": "Seasonally adjusted retail-activity growth signal",
    }
    country_records = []
    country_keys = []
    for code in status["eligible_countries"]:
        key = f"country_{code}"
        country_keys.append(key)
        country_backtest = backtest[backtest["country_code"] == code].copy()
        historical = country_backtest[[
            "target_quarter", "actual", "prediction_candidate", "information_date",
            "indicator_last_month", "indicator_release_date", "indicator_types",
            *attribution_columns,
        ]].rename(columns={"prediction_candidate": "nowcast"})
        historical["region"] = key
        historical["estimate_type"] = "matched_origin_nowcast"
        historical["is_forecast"] = False

        country_forecasts = forecasts[forecasts["country_code"] == code].copy()
        forecast_rows = country_forecasts[[
            "target_quarter", "prediction", "information_date", "indicator_last_month",
            "indicator_release_date", "indicator_types", *attribution_columns,
        ]].rename(columns={"prediction": "nowcast"})
        country_targets = targets[targets["country_code"] == code][
            ["target_quarter", "gdp_growth_saar"]
        ].rename(columns={"gdp_growth_saar": "actual"})
        forecast_rows = forecast_rows.merge(
            country_targets, on="target_quarter", how="left", validate="one_to_one"
        )
        forecast_rows["region"] = key
        forecast_rows["estimate_type"] = "current_forecast"
        forecast_rows["is_forecast"] = True
        records = pd.concat([historical, forecast_rows], ignore_index=True).sort_values(
            "target_quarter"
        )
        records["q"] = records.pop("target_quarter").dt.strftime("%Y-%m")
        for column in ["information_date", "indicator_last_month", "indicator_release_date"]:
            records[column] = pd.to_datetime(records[column]).dt.strftime("%Y-%m-%d")
        country_records.extend(json.loads(records.to_json(orient="records")))

        item = status["metadata"][code]
        country_panel = panel[panel["member"] == code]
        indicators = []
        for indicator, group in country_panel.groupby("indicator", sort=True):
            indicators.append({
                "indicator": indicator,
                "description": descriptions[indicator],
                "sources": sorted(group["source"].dropna().unique().tolist()),
                "series_count": int(group["series_id"].nunique()),
                "members": [code],
                "last_reference_month": group["reference_month"].max().strftime("%Y-%m-%d"),
                "last_release_date": group["release_date"].max().strftime("%Y-%m-%d"),
                "vintage_quality": ", ".join(sorted(group["vintage_quality"].dropna().unique())),
            })
        detail["metadata"][key] = {
            "target_description": f"{item['country_name']} real GDP growth, initial release",
            "target_sources": [item["target_source"]],
            "target_series_ids": [item["target_series_id"]],
            "target_vintage_quality": item["target_vintage_quality"],
            "model_id": status["model_id"],
            "parent_region": item["parent_region"],
            "comparison": comparison_by_country[code],
            "indicators": indicators,
        }
        detail["labels"][key] = item["country_name"]
    detail["keys"] = [*REGIONS, *country_keys]
    detail["records"].extend(country_records)
    detail["country_status"] = {
        "model_id": status["model_id"],
        "country_count": status["country_count"],
        "caveat": status["caveat"],
        "regional_aggregation_changed": status["regional_aggregation_changed"],
        "frozen_shadow_forecasts_changed": status["frozen_shadow_forecasts_changed"],
        "excluded_countries": status.get("excluded_countries", {}),
    }
    return detail


def build_html() -> Path:
    with (JSON / "decomposition_export.json").open() as handle:
        bundle = json.load(handle)
    indicator_columns = list(bundle["attribution_metadata"])
    indicator_panel = pd.read_csv(
        CSV / "panel_monthly.csv", index_col=0, parse_dates=True
    ).sort_index()
    missing_indicators = sorted(set(indicator_columns) - set(indicator_panel.columns))
    if missing_indicators:
        raise RuntimeError(
            f"monthly panel is missing dashboard indicators: {missing_indicators}"
        )
    indicator_panel = indicator_panel.loc[
        indicator_panel.index >= pd.Timestamp(f"{bundle['chart_start']}-01"),
        indicator_columns,
    ].copy()
    indicator_panel.index.name = "date"
    indicator_history = indicator_panel.reset_index()
    indicator_history["date"] = indicator_history["date"].dt.strftime("%Y-%m")
    bundle["indicator_history"] = json.loads(
        indicator_history.to_json(orient="records")
    )
    with (JSON / "backtest_summary.json").open() as handle:
        summary = json.load(handle)
    with (JSON / "model_registry.json").open() as handle:
        registry = json.load(handle)
    with (JSON / "regional_model_status.json").open() as handle:
        regional_status = json.load(handle)
    with (JSON / "regional_activity_backtest_summary.json").open() as handle:
        regional_activity_backtest = json.load(handle)
    regional_backtest = next(
        item for item in regional_activity_backtest["candidate_summaries"]
        if item["candidate_model_id"] == regional_activity_backtest["selected_model_id"]
    )
    use_activity_candidate = bool(
        regional_status.get("regional_multi_indicator_candidate", {}).get("promoted")
    )
    comparison_name = (
        "regional_activity_comparison.csv" if use_activity_candidate
        else "regional_comparison.csv"
    )
    regional_comparison = pd.read_csv(CSV / comparison_name, parse_dates=["target_quarter"])
    regional_comparison["q"] = regional_comparison.pop("target_quarter").dt.strftime("%Y-%m")
    regional_history = build_regional_history(use_activity_candidate=use_activity_candidate)
    with (JSON / "regional_shadow_status.json").open() as handle:
        shadow_status = json.load(handle)
    with (JSON / "regional_gdp_vintage_status.json").open() as handle:
        regional_vintage_status = json.load(handle)
    with (JSON / "regional_first_release_backtest_summary.json").open() as handle:
        regional_vintage_backtest = json.load(handle)
    with (JSON / "residual_vintage_status.json").open() as handle:
        residual_vintage_status = json.load(handle)
    with (JSON / "regional_financial_backtest_summary.json").open() as handle:
        regional_financial_backtest = json.load(handle)
    with (JSON / "regional_financial_panel_status.json").open() as handle:
        regional_financial_panel_status = json.load(handle)
    with (JSON / "regional_credit_market_backtest_summary.json").open() as handle:
        regional_credit_market_backtest = json.load(handle)
    with (JSON / "regional_credit_market_panel_status.json").open() as handle:
        regional_credit_market_panel_status = json.load(handle)
    with (JSON / "provider_attestation_status.json").open() as handle:
        provider_attestation = json.load(handle)
    shadow_forecasts = pd.read_csv(CSV / "regional_shadow_forecasts.csv")
    shadow_scores = pd.read_csv(CSV / "regional_shadow_scores.csv")
    shadow_predictions = shadow_forecasts.pivot(
        index="target_quarter", columns="model_role", values="prediction"
    ).reset_index()
    shadow_dates = shadow_forecasts.groupby("target_quarter", as_index=False)[
        "information_date"
    ].min()
    shadow_records = shadow_predictions.merge(
        shadow_dates, on="target_quarter", validate="one_to_one"
    )
    if not shadow_scores.empty:
        actuals = shadow_scores.groupby("target_quarter", as_index=False)["actual"].first()
        winners = shadow_scores.loc[
            shadow_scores.groupby("target_quarter")["absolute_error"].idxmin(),
            ["target_quarter", "model_role"],
        ].rename(columns={"model_role": "winner"})
        shadow_records = shadow_records.merge(
            actuals.merge(winners, on="target_quarter", validate="one_to_one"),
            on="target_quarter", how="left", validate="one_to_one",
        )
    else:
        shadow_records["actual"] = None
        shadow_records["winner"] = None
    winner_labels = {
        "top_down": "Top-down",
        "regional_selected": "Selected regional",
        "regional_ar1": "Regional AR(1)",
    }
    shadow_records["winner_label"] = shadow_records["winner"].map(winner_labels)
    shadow_records["q"] = pd.to_datetime(
        shadow_records.pop("target_quarter")
    ).dt.strftime("%Y-%m")
    regional = {
        "status": regional_status,
        "records": json.loads(regional_comparison.to_json(orient="records")),
        "history": json.loads(regional_history.to_json(orient="records")),
        "geography_detail": add_country_geography_detail(
            build_geography_detail(regional_activity_backtest["selected_model_id"])
        ),
        "backtest": regional_backtest,
        "vintage": {
            "status": regional_vintage_status,
            "backtest": regional_vintage_backtest,
        },
        "residual_vintage": residual_vintage_status,
        "financial": {
            "backtest": regional_financial_backtest,
            "panel": regional_financial_panel_status,
        },
        "credit_market": {
            "backtest": regional_credit_market_backtest,
            "panel": regional_credit_market_panel_status,
        },
        "provider_attestation": provider_attestation,
        "shadow": {
            "status": shadow_status,
            "records": json.loads(shadow_records.to_json(orient="records")),
        },
    }
    html = TEMPLATE_PATH.read_text().replace(
        "__BUNDLE__", json.dumps(bundle, separators=(",", ":"))
    )
    html = html.replace("__SUMMARY__", json.dumps(summary, separators=(",", ":")))
    html = html.replace("__REGISTRY__", json.dumps(registry, separators=(",", ":")))
    html = html.replace(
        "__REGIONAL__", json.dumps(regional, separators=(",", ":"), ensure_ascii=False)
    )
    validate_self_contained_html(html)
    HTML_PATH.parent.mkdir(exist_ok=True)
    HTML_PATH.write_text(html)
    return HTML_PATH


def build_pdf() -> Path:
    if not CHROME.exists():
        raise RuntimeError(f"Chrome not found at {CHROME}")
    PDF_PATH.parent.mkdir(exist_ok=True)
    subprocess.run([
        str(CHROME), "--headless", "--disable-gpu", "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}", HTML_PATH.resolve().as_uri(),
    ], check=True)
    return PDF_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    print(f"built {build_html()}")
    if args.pdf:
        print(f"built {build_pdf()}")
