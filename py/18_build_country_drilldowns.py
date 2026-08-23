"""Build development-only country nowcast drilldowns for residual-region members."""
from __future__ import annotations

import json

import pandas as pd

from paths import CSV, JSON
from regional_model import regional_ar1_forecasts, regional_multi_indicator_forecasts


MODEL_ID = "country_activity_shrunk_development_v2"
BACKTEST_PATH = CSV / "country_activity_backtest.csv"
FORECAST_PATH = CSV / "country_activity_forecasts.csv"
STATUS_PATH = JSON / "country_activity_status.json"
COUNTRY_NAMES = {
    "AUS": "Australia",
    "BRA": "Brazil",
    "CAN": "Canada",
    "GBR": "United Kingdom",
    "IDN": "Indonesia",
    "KOR": "South Korea",
    "MEX": "Mexico",
    "TUR": "Türkiye",
    "ZAF": "South Africa",
    "CHE": "Switzerland",
    "CHL": "Chile",
    "COL": "Colombia",
    "CRI": "Costa Rica",
    "CZE": "Czechia",
    "DNK": "Denmark",
    "HUN": "Hungary",
    "ISL": "Iceland",
    "ISR": "Israel",
    "NOR": "Norway",
    "NZL": "New Zealand",
    "POL": "Poland",
    "SWE": "Sweden",
}
BASE_COUNTRIES = {"AUS", "BRA", "CAN", "GBR", "IDN", "KOR", "MEX", "TUR", "ZAF"}
FEATURE_ORDER = ["cli", "industrial_production", "retail_activity"]
ATTRIBUTION_COLUMNS = [
    "attr_ar1_baseline", "attr_ridge_intercept", "attr_lagged_gdp",
    "attr_cli_gap", "attr_cli_delta", "attr_industrial_production",
    "attr_retail_activity", "attr_financial_conditions", "attr_clip_adjustment",
]


def _target_frame(country: pd.DataFrame, parent_region: str) -> pd.DataFrame:
    target = country.rename(columns={"country_code": "country"}).copy()
    target["region"] = parent_region
    target["seasonal_adjustment"] = "SAAR"
    target["unit"] = "annualized_qoq_growth_percent"
    return target[[
        "target_quarter", "region", "gdp_growth_saar", "source", "series_id",
        "seasonal_adjustment", "unit", "vintage_quality", "release_date",
    ]]


def _indicator_frame(activity: pd.DataFrame, code: str, parent_region: str) -> pd.DataFrame:
    panel = activity[activity["member"] == code].copy()
    panel["region"] = parent_region
    return panel


def main() -> None:
    run_config = json.loads((JSON / "run_config.json").read_text())
    information_date = pd.Timestamp(run_config["information_date"])
    catalog = json.loads((JSON / "regional_catalog.json").read_text())
    spec = catalog["multi_indicator_blocks"]
    residual_catalog = json.loads((JSON / "residual_vintage_catalog.json").read_text())
    countries = pd.read_csv(
        CSV / "residual_country_gdp_first_release.csv",
        parse_dates=["target_quarter", "release_date", "vintage_date"],
    )
    activity = pd.read_csv(
        CSV / "regional_activity_panel.csv",
        parse_dates=["reference_month", "release_date"],
    )
    extension_path = CSV / "country_indicator_extension.csv"
    if extension_path.exists():
        extension = pd.read_csv(
            extension_path, parse_dates=["reference_month", "release_date"]
        )
        activity = pd.concat([activity, extension], ignore_index=True)
    parent_by_country = {
        member: region
        for region, group in residual_catalog["groups"].items()
        for member in group["members"]
    }
    for code, parent_region in parent_by_country.items():
        activity.loc[activity["member"].eq(code), "region"] = parent_region

    discovered = sorted(
        set(COUNTRY_NAMES) & set(countries["country_code"]) & set(activity["member"])
    )
    exclusions = {}
    available = []
    first_cutoff = pd.Timestamp("2020-07-01")
    for code in sorted(COUNTRY_NAMES):
        country = countries[countries["country_code"] == code]
        member_panel = activity[activity["member"] == code]
        if country.empty:
            exclusions[code] = "No true-vintage quarterly GDP target."
        elif member_panel.empty:
            exclusions[code] = "No verified OECD CLI, production, or retail activity series."
        elif int((country["target_quarter"] <= first_cutoff).sum()) < 21:
            exclusions[code] = "Insufficient pre-2021 GDP history for the 20-quarter ridge design."
        elif member_panel["reference_month"].max() < pd.Timestamp("2021-01-01"):
            exclusions[code] = "Verified activity series ends before the evaluation window."
        else:
            available.append(code)
    if not BASE_COUNTRIES.issubset(available):
        raise RuntimeError(f"baseline country drilldown coverage mismatch: {available}")
    forecast_quarters = pd.read_csv(
        CSV / "regional_benchmark_forecasts.csv", parse_dates=["target_quarter"]
    )["target_quarter"].drop_duplicates().sort_values()
    backtest_rows = []
    forecast_rows = []
    metadata = {}
    for code in available:
        country = countries[countries["country_code"] == code].sort_values("target_quarter")
        member_panel = activity[activity["member"] == code]
        parents = member_panel["region"].unique()
        if len(parents) != 1:
            raise RuntimeError(f"{code}: ambiguous indicator parent region")
        parent_region = parents[0]
        target = _target_frame(country, parent_region)
        indicators = _indicator_frame(activity, code, parent_region)
        feature_types = [name for name in FEATURE_ORDER if name in set(indicators["indicator"])]
        evaluation = country[country["target_quarter"] >= pd.Timestamp("2021-01-01")]
        for actual in evaluation.itertuples(index=False):
            quarter = pd.Timestamp(actual.target_quarter)
            origin = quarter + pd.Timedelta(days=44)
            cutoff = quarter - pd.DateOffset(months=6)
            training = target[
                (target["target_quarter"] <= cutoff)
                & (target["release_date"] <= origin)
            ]
            if actual.release_date <= origin:
                raise RuntimeError(f"{code} {quarter.date()}: target available at forecast origin")
            ar1 = regional_ar1_forecasts(training, [quarter]).iloc[0]
            candidate = regional_multi_indicator_forecasts(
                training,
                indicators,
                [quarter],
                origin,
                model_id=MODEL_ID,
                feature_types=feature_types,
                ridge_penalty=float(spec["ridge_penalty"]),
                ar1_blend_weight=float(spec["ar1_blend_weight"]),
                require_complete_targets=False,
                require_cli="cli" in feature_types,
            ).iloc[0]
            row = {
                "target_quarter": quarter,
                "country_code": code,
                "country_name": COUNTRY_NAMES[code],
                "parent_region": parent_region,
                "actual": float(actual.gdp_growth_saar),
                "prediction_ar1": float(ar1.prediction),
                "prediction_candidate": float(candidate.prediction),
                "information_date": origin,
                "target_data_cutoff": cutoff,
                "target_release_date": actual.release_date,
                "indicator_types": candidate.indicator_types,
                "indicator_last_month": candidate.indicator_last_month,
                "indicator_release_date": candidate.indicator_release_date,
                "candidate_model_id": MODEL_ID,
                "target_vintage_quality": "true_vintage",
            }
            row.update({column: float(candidate.get(column, 0.0)) for column in ATTRIBUTION_COLUMNS})
            row["absolute_error_ar1"] = abs(row["actual"] - row["prediction_ar1"])
            row["absolute_error_candidate"] = abs(row["actual"] - row["prediction_candidate"])
            backtest_rows.append(row)

        current_target = target[target["release_date"] <= information_date]
        current = regional_multi_indicator_forecasts(
            current_target,
            indicators,
            forecast_quarters,
            information_date,
            model_id=MODEL_ID,
            feature_types=feature_types,
            ridge_penalty=float(spec["ridge_penalty"]),
            ar1_blend_weight=float(spec["ar1_blend_weight"]),
            require_complete_targets=False,
            require_cli="cli" in feature_types,
        )
        for candidate in current.itertuples(index=False):
            row = {
                "target_quarter": candidate.target_quarter,
                "country_code": code,
                "country_name": COUNTRY_NAMES[code],
                "parent_region": parent_region,
                "prediction": float(candidate.prediction),
                "information_date": information_date,
                "target_last_quarter": candidate.target_last_quarter,
                "indicator_types": candidate.indicator_types,
                "indicator_last_month": candidate.indicator_last_month,
                "indicator_release_date": candidate.indicator_release_date,
                "model_id": MODEL_ID,
                "target_vintage_quality": "true_vintage",
            }
            row.update({column: float(getattr(candidate, column, 0.0)) for column in ATTRIBUTION_COLUMNS})
            forecast_rows.append(row)
        metadata[code] = {
            "country_name": COUNTRY_NAMES[code],
            "parent_region": parent_region,
            "target_series_id": country["series_id"].iloc[0],
            "target_source": country["source"].iloc[0],
            "target_vintage_quality": "true_vintage",
            "target_start": country["target_quarter"].min().date().isoformat(),
            "target_end": country["target_quarter"].max().date().isoformat(),
            "feature_types": feature_types,
            "indicator_series": sorted(indicators["series_id"].unique().tolist()),
        }
    backtest = pd.DataFrame(backtest_rows).sort_values(["target_quarter", "country_code"])
    forecasts = pd.DataFrame(forecast_rows).sort_values(["target_quarter", "country_code"])
    for frame, prediction in [(backtest, "prediction_candidate"), (forecasts, "prediction")]:
        if not frame[ATTRIBUTION_COLUMNS].sum(axis=1).sub(frame[prediction]).abs().lt(1e-9).all():
            raise RuntimeError("country predictive attributions do not reconcile")
    backtest.to_csv(BACKTEST_PATH, index=False)
    forecasts.to_csv(FORECAST_PATH, index=False)
    comparisons = []
    for code, group in backtest.groupby("country_code"):
        ar1_mae = float(group["absolute_error_ar1"].mean())
        candidate_mae = float(group["absolute_error_candidate"].mean())
        passed = candidate_mae < ar1_mae
        comparisons.append({
            "country_code": code,
            "country_name": COUNTRY_NAMES[code],
            "observations": int(len(group)),
            "ar1_mae": ar1_mae,
            "candidate_mae": candidate_mae,
            "relative_mae_improvement_percent": 100 * (ar1_mae - candidate_mae) / ar1_mae,
            "candidate_mae_win": passed,
            "development_status": (
                "passes_ar1_benchmark" if passed else "benchmark_only"
            ),
        })
    passing = [item["country_code"] for item in comparisons if item["candidate_mae_win"]]
    benchmark_only = [
        item["country_code"] for item in comparisons if not item["candidate_mae_win"]
    ]
    status = {
        "schema_version": "1.0",
        "information_date": information_date.date().isoformat(),
        "model_id": MODEL_ID,
        "selection_use": "development_dashboard_drilldown_only",
        "regional_aggregation_changed": False,
        "frozen_shadow_forecasts_changed": False,
        "eligible_countries": available,
        "discovered_countries": discovered,
        "excluded_countries": exclusions,
        "country_count": len(available),
        "backtest_rows": int(len(backtest)),
        "forecast_rows": int(len(forecasts)),
        "metadata": metadata,
        "comparisons": comparisons,
        "governance": {
            "promotion_rule": "Candidate MAE must be strictly below matched-origin AR(1) MAE.",
            "passing_countries": passing,
            "benchmark_only_countries": benchmark_only,
            "passing_count": len(passing),
            "benchmark_only_count": len(benchmark_only),
            "dashboard_rule": (
                "All eligible models remain visible; benchmark-only countries are "
                "explicitly labeled and are not promoted."
            ),
        },
        "caveat": (
            "Country targets are true FRED/ALFRED initial releases, while indicator "
            "availability uses reconstructed provider lags. These drilldowns do not enter "
            "the regional PPP accounting model."
        ),
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
