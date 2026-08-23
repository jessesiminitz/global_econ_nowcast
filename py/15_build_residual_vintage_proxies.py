"""Build and evaluate country-based first-release residual-region proxies."""
from __future__ import annotations

import json

import pandas as pd

from data_contracts import AsOfStore, file_sha256
from paths import CSV, DATA, JSON


CATALOG_PATH = JSON / "residual_vintage_catalog.json"
VINTAGE_SNAPSHOT_PATH = JSON / "residual_first_release_snapshot.json"
PPP_SNAPSHOT_PATH = JSON / "residual_ppp_snapshot.json"
COUNTRY_OUTPUT_PATH = CSV / "residual_country_gdp_first_release.csv"
WEIGHT_OUTPUT_PATH = CSV / "residual_country_ppp_weights.csv"
GROUP_OUTPUT_PATH = CSV / "residual_group_first_release_proxies.csv"
BACKTEST_OUTPUT_PATH = CSV / "residual_group_backtest_first_release.csv"
STATUS_PATH = JSON / "residual_vintage_status.json"
STORE_PATH = DATA / "asof.sqlite"


def _to_saar(value: float) -> float:
    return ((1.0 + float(value) / 100.0) ** 4 - 1.0) * 100.0


def _snapshot_values(payload: dict) -> pd.DataFrame:
    rows = []
    for code, series in payload["series"].items():
        for observation in series["observations"]:
            rows.append({
                "weight_year": int(observation["reference_period"][:4]),
                "code": code,
                "ppp_value": float(observation["value"]),
                "vintage_quality": series["vintage_quality"],
            })
    return pd.DataFrame(rows)


def build_residual_vintage_proxies(*, update_store: bool = True) -> tuple[dict, pd.DataFrame]:
    catalog = json.loads(CATALOG_PATH.read_text())
    vintage_snapshot = json.loads(VINTAGE_SNAPSHOT_PATH.read_text())
    ppp_snapshot = json.loads(PPP_SNAPSHOT_PATH.read_text())
    information_date = pd.Timestamp(catalog["information_date"])

    country_rows = []
    for code, series_id in catalog["country_series"].items():
        payload = vintage_snapshot["series"].get(series_id)
        if payload is None or payload["vintage_quality"] != "true_vintage":
            raise ValueError(f"missing true-vintage GDP response for {code}: {series_id}")
        for observation in payload["observations"]:
            release = pd.Timestamp(observation["release_date"])
            vintage = pd.Timestamp(observation["vintage_date"])
            if release != vintage or release > information_date:
                raise RuntimeError(f"invalid initial-release date for {code}")
            country_rows.append({
                "target_quarter": pd.Timestamp(observation["reference_period"]),
                "country_code": code,
                "gdp_growth_saar": _to_saar(observation["value"]),
                "native_qoq_growth": float(observation["value"]),
                "release_date": release,
                "vintage_date": vintage,
                "series_id": series_id,
                "source": "fred",
                "vintage_quality": "true_vintage",
            })
    countries = pd.DataFrame(country_rows).sort_values(["target_quarter", "country_code"])
    if countries.duplicated(["target_quarter", "country_code"]).any():
        raise RuntimeError("duplicate country first-release keys")
    countries.to_csv(COUNTRY_OUTPUT_PATH, index=False)

    ppp = _snapshot_values(ppp_snapshot)
    if not ppp["vintage_quality"].eq("latest_vintage").all():
        raise RuntimeError("PPP snapshot must remain explicitly latest-vintage")
    wide = ppp.pivot(index="weight_year", columns="code", values="ppp_value")
    group_specs = catalog["groups"]
    coverage_rows = []
    for year, row in wide.iterrows():
        denominators = {
            "other_advanced": row["OED"] - row["USA"] - row["EMU"] - row["JPN"],
            "other_emerging": row["WLD"] - row["OED"] - row["CHN"] - row["IND"],
        }
        for region, spec in group_specs.items():
            member_total = sum(float(row[code]) for code in spec["members"])
            coverage_rows.append({
                "weight_year": int(year),
                "region": region,
                "member_ppp_total": member_total,
                "region_ppp_denominator": float(denominators[region]),
                "ppp_coverage_ratio": member_total / float(denominators[region]),
                "minimum_ppp_coverage": float(catalog["minimum_ppp_coverage"]),
                "maximum_ppp_coverage": float(catalog["maximum_ppp_coverage"]),
                "coverage_passed": (
                    member_total / float(denominators[region])
                    >= float(catalog["minimum_ppp_coverage"])
                    and member_total / float(denominators[region])
                    <= float(catalog["maximum_ppp_coverage"])
                ),
                "vintage_quality": "latest_vintage",
            })
    coverage = pd.DataFrame(coverage_rows)
    country_weights = []
    for record in coverage.itertuples(index=False):
        spec = group_specs[record.region]
        member_values = wide.loc[record.weight_year, spec["members"]]
        for code, value in member_values.items():
            country_weights.append({
                "weight_year": record.weight_year,
                "region": record.region,
                "country_code": code,
                "within_proxy_weight": float(value / member_values.sum()),
                "ppp_coverage_ratio": record.ppp_coverage_ratio,
                "coverage_passed": record.coverage_passed,
                "vintage_quality": "latest_vintage",
            })
    country_weights = pd.DataFrame(country_weights)
    country_weights.to_csv(WEIGHT_OUTPUT_PATH, index=False)

    lag = int(catalog["weight_lag_years"])
    group_rows = []
    for quarter, quarter_frame in countries.groupby("target_quarter"):
        weight_year = quarter.year - lag
        for region, spec in group_specs.items():
            members = quarter_frame[quarter_frame["country_code"].isin(spec["members"])]
            if set(members["country_code"]) != set(spec["members"]):
                continue
            weights = country_weights[
                (country_weights["weight_year"] == weight_year)
                & (country_weights["region"] == region)
            ]
            if set(weights["country_code"]) != set(spec["members"]):
                continue
            merged = members.merge(weights, on="country_code", validate="one_to_one")
            group_rows.append({
                "target_quarter": quarter,
                "region": region,
                "gdp_growth_saar": float(
                    (merged["gdp_growth_saar"] * merged["within_proxy_weight"]).sum()
                ),
                "release_date": merged["release_date"].max(),
                "vintage_date": merged["vintage_date"].max(),
                "weight_year": weight_year,
                "ppp_coverage_ratio": float(merged["ppp_coverage_ratio"].iloc[0]),
                "coverage_passed": bool(merged["coverage_passed"].iloc[0]),
                "member_count": len(spec["members"]),
                "members": "+".join(spec["members"]),
                "target_quality": "true_country_releases_latest_vintage_weights_proxy",
            })
    groups = pd.DataFrame(group_rows).sort_values(["target_quarter", "region"])
    groups.to_csv(GROUP_OUTPUT_PATH, index=False)

    selected_model_id = json.loads(
        (JSON / "regional_activity_backtest_summary.json").read_text()
    )["selected_model_id"]
    backtest = pd.read_csv(
        CSV / "regional_activity_backtest.csv", parse_dates=["target_quarter", "information_date"]
    )
    backtest = backtest[backtest["candidate_model_id"] == selected_model_id]
    rescored = backtest.merge(
        groups, on=["target_quarter", "region"], how="inner", validate="one_to_one",
        suffixes=("_latest", "_first_release_proxy"),
    ).rename(columns={
        "actual": "actual_latest_vintage",
        "gdp_growth_saar": "actual_first_release_proxy",
    })
    if not rescored["release_date"].gt(rescored["information_date"]).all():
        raise RuntimeError("a residual proxy target was available at the forecast origin")
    for model in ("ar1", "candidate"):
        rescored[f"absolute_error_{model}_first_release_proxy"] = (
            rescored["actual_first_release_proxy"] - rescored[f"prediction_{model}"]
        ).abs()
    rescored["candidate_minus_ar1_first_release_proxy"] = (
        rescored["absolute_error_candidate_first_release_proxy"]
        - rescored["absolute_error_ar1_first_release_proxy"]
    )
    backtest_columns = [
        "target_quarter", "information_date", "region", "release_date",
        "actual_first_release_proxy", "actual_latest_vintage", "prediction_ar1",
        "prediction_candidate", "absolute_error_ar1_first_release_proxy",
        "absolute_error_candidate_first_release_proxy",
        "candidate_minus_ar1_first_release_proxy", "ppp_coverage_ratio",
        "coverage_passed", "weight_year", "members", "candidate_model_id",
    ]
    rescored[backtest_columns].sort_values(["target_quarter", "region"]).to_csv(
        BACKTEST_OUTPUT_PATH, index=False
    )

    comparisons = []
    for region, group in rescored.groupby("region"):
        ar1_mae = float(group["absolute_error_ar1_first_release_proxy"].mean())
        candidate_mae = float(group["absolute_error_candidate_first_release_proxy"].mean())
        comparisons.append({
            "region": region,
            "observations": int(len(group)),
            "evaluation_start": group["target_quarter"].min().date().isoformat(),
            "evaluation_end": group["target_quarter"].max().date().isoformat(),
            "minimum_ppp_coverage": float(group["ppp_coverage_ratio"].min()),
            "maximum_ppp_coverage": float(group["ppp_coverage_ratio"].max()),
            "coverage_threshold": float(catalog["minimum_ppp_coverage"]),
            "maximum_coverage_threshold": float(catalog["maximum_ppp_coverage"]),
            "coverage_passed_all_quarters": bool(group["coverage_passed"].all()),
            "ar1_mae": ar1_mae,
            "candidate_mae": candidate_mae,
            "relative_mae_improvement_percent": (
                100.0 * (ar1_mae - candidate_mae) / ar1_mae if ar1_mae else None
            ),
            "candidate_mae_win": candidate_mae < ar1_mae,
        })

    if update_store:
        store_rows = [{
            "series_id": f"country_gdp_growth_saar:{row.country_code}",
            "reference_period": row.target_quarter,
            "release_date": row.release_date,
            "vintage_date": row.vintage_date,
            "release_type": "first_release",
            "value": row.gdp_growth_saar,
            "vintage_quality": "true_vintage",
        } for row in countries.itertuples(index=False)]
        with AsOfStore(STORE_PATH) as store:
            store.upsert_target_releases(store_rows)

    status = {
        "schema_version": "1.0",
        "information_date": catalog["information_date"],
        "country_first_release_rows": int(len(countries)),
        "group_proxy_rows": int(len(groups)),
        "backtest_rows": int(len(rescored)),
        "minimum_ppp_coverage": float(catalog["minimum_ppp_coverage"]),
        "maximum_ppp_coverage": float(catalog["maximum_ppp_coverage"]),
        "coverage": json.loads(coverage.to_json(orient="records")),
        "comparisons": comparisons,
        "china": catalog["china"],
        "complete_seven_region_target": False,
        "eligible_for_ppp_aggregate_scoring": False,
        "selection_use": "sensitivity_only_frozen_model_no_retuning",
        "classification_mismatch": group_specs["other_advanced"]["classification_note"],
        "excluded_series": catalog["excluded_series"],
        "publication_blockers": [
            catalog["china"]["reason"],
            "Other emerging country vintages fail the 80%-105% PPP reconciliation band.",
            "Country first releases use latest-vintage t-2 PPP weights.",
        ],
        "inputs": {
            "catalog_sha256": file_sha256(CATALOG_PATH),
            "vintage_snapshot_sha256": file_sha256(VINTAGE_SNAPSHOT_PATH),
            "ppp_snapshot_sha256": file_sha256(PPP_SNAPSHOT_PATH),
        },
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    regional_status_path = JSON / "regional_model_status.json"
    regional_status = json.loads(regional_status_path.read_text())
    regional_status["residual_first_release_proxies"] = {
        "country_first_release_rows": status["country_first_release_rows"],
        "backtest_rows": status["backtest_rows"],
        "comparisons": comparisons,
        "coverage_band": [
            status["minimum_ppp_coverage"], status["maximum_ppp_coverage"]
        ],
        "coverage_qualified_regions": [
            item["region"] for item in comparisons
            if item["coverage_passed_all_quarters"]
        ],
        "coverage_failed_regions": [
            item["region"] for item in comparisons
            if not item["coverage_passed_all_quarters"]
        ],
        "selection_use": status["selection_use"],
    }
    regional_status["publication_blockers"] = [
        item for item in regional_status["publication_blockers"]
        if "quarterly seasonally adjusted real-GDP first-release" not in item
        and "Other emerging country vintages" not in item
    ]
    regional_status["publication_blockers"].extend(status["publication_blockers"][:2])
    regional_status_path.write_text(
        json.dumps(regional_status, indent=2, sort_keys=True) + "\n"
    )

    regional_vintage_path = JSON / "regional_gdp_vintage_status.json"
    regional_vintage = json.loads(regional_vintage_path.read_text())
    regional_vintage["residual_country_aggregates"] = {
        "coverage_qualified_regions": regional_status[
            "residual_first_release_proxies"
        ]["coverage_qualified_regions"],
        "coverage_failed_regions": regional_status[
            "residual_first_release_proxies"
        ]["coverage_failed_regions"],
        "comparisons": comparisons,
        "country_first_release_rows": status["country_first_release_rows"],
        "target_quality": "true_country_releases_latest_vintage_weights_proxy",
    }
    regional_vintage["remaining_blocker"] = (
        "A seven-region first-release target remains unavailable: China has no "
        "compatible quarterly vintage and other-emerging country coverage is only "
        "about 17.5% of its PPP block."
    )
    regional_vintage_path.write_text(
        json.dumps(regional_vintage, indent=2, sort_keys=True) + "\n"
    )
    return status, rescored


if __name__ == "__main__":
    result, _ = build_residual_vintage_proxies()
    print(json.dumps(result, indent=2, sort_keys=True))
