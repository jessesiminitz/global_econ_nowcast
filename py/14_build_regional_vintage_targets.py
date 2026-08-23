"""Build governed regional first-release targets from a frozen MCP snapshot."""
from __future__ import annotations

import json

import pandas as pd

from data_contracts import AsOfStore, file_sha256
from paths import CSV, DATA, JSON, ROOT
from regional_model import REQUIRED_REGIONS


CATALOG_PATH = JSON / "regional_vintage_catalog.json"
SNAPSHOT_PATH = JSON / "regional_first_release_snapshot.json"
OUTPUT_PATH = CSV / "regional_gdp_first_release.csv"
STATUS_PATH = JSON / "regional_gdp_vintage_status.json"
BACKTEST_PATH = CSV / "regional_activity_backtest_first_release.csv"
BACKTEST_SUMMARY_PATH = JSON / "regional_first_release_backtest_summary.json"
STORE_PATH = DATA / "asof.sqlite"


def _transform(value: float, transform: str) -> float:
    if transform == "identity_saar":
        return float(value)
    if transform == "qoq_rate_to_saar":
        return ((1.0 + float(value) / 100.0) ** 4 - 1.0) * 100.0
    raise ValueError(f"unsupported vintage target transform: {transform}")


def build_vintage_targets(*, update_store: bool = True) -> tuple[pd.DataFrame, dict]:
    catalog = json.loads(CATALOG_PATH.read_text())
    snapshot = json.loads(SNAPSHOT_PATH.read_text())
    if snapshot["source"] != catalog["source"]:
        raise ValueError("vintage snapshot source does not match catalog")
    if snapshot["vintage_mode"] != "initial_release":
        raise ValueError("regional vintage snapshot must contain initial releases")

    records = []
    for region, spec in catalog["series"].items():
        payload = snapshot["series"].get(spec["series_id"])
        if payload is None:
            raise ValueError(f"vintage snapshot missing {spec['series_id']}")
        if payload["vintage_quality"] != "true_vintage":
            raise ValueError(f"{spec['series_id']} is not a true-vintage response")
        for observation in payload["observations"]:
            release_date = observation.get("release_date")
            vintage_date = observation.get("vintage_date")
            if not release_date or not vintage_date:
                raise ValueError(f"{spec['series_id']} has an undated vintage")
            records.append({
                "target_quarter": pd.Timestamp(observation["reference_period"]),
                "region": region,
                "gdp_growth_saar": _transform(observation["value"], spec["transform"]),
                "native_value": float(observation["value"]),
                "release_date": pd.Timestamp(release_date),
                "vintage_date": pd.Timestamp(vintage_date),
                "realtime_end": observation.get("realtime_end"),
                "source": catalog["source"],
                "series_id": spec["series_id"],
                "frequency": spec["frequency"],
                "seasonal_adjustment": spec["seasonal_adjustment"],
                "native_unit": spec["native_unit"],
                "transform": spec["transform"],
                "vintage_quality": payload["vintage_quality"],
                "geographic_match": spec["geographic_match"],
            })
    frame = pd.DataFrame(records).sort_values(["target_quarter", "region"])
    if frame.duplicated(["target_quarter", "region"]).any():
        raise RuntimeError("duplicate regional first-release target keys")
    if not frame["release_date"].eq(frame["vintage_date"]).all():
        raise RuntimeError("initial-release rows must use their first vintage date")
    if not frame["release_date"].le(pd.Timestamp(snapshot["information_date"])).all():
        raise RuntimeError("regional vintage snapshot includes a future release")
    frame.to_csv(OUTPUT_PATH, index=False)

    store_rows = [{
        "series_id": f"regional_gdp_growth_saar:{row.region}",
        "reference_period": row.target_quarter,
        "release_date": row.release_date,
        "vintage_date": row.vintage_date,
        "release_type": "first_release",
        "value": row.gdp_growth_saar,
        "vintage_quality": "true_vintage",
    } for row in frame.itertuples(index=False)]
    if update_store:
        with AsOfStore(STORE_PATH) as store:
            store.upsert_target_releases(store_rows)

    activity_summary = json.loads(
        (JSON / "regional_activity_backtest_summary.json").read_text()
    )
    selected_model_id = activity_summary["selected_model_id"]
    development = pd.read_csv(
        CSV / "regional_activity_backtest.csv", parse_dates=["target_quarter", "information_date"]
    )
    development = development[
        development["candidate_model_id"] == selected_model_id
    ].copy()
    vintage = frame.rename(columns={
        "gdp_growth_saar": "actual_first_release",
        "release_date": "first_release_date",
        "vintage_date": "first_vintage_date",
    })[[
        "target_quarter", "region", "actual_first_release", "first_release_date",
        "first_vintage_date", "series_id", "geographic_match",
    ]]
    rescored = development.merge(
        vintage, on=["target_quarter", "region"], how="inner", validate="one_to_one"
    ).rename(columns={"actual": "actual_latest_vintage"})
    if not rescored["first_release_date"].gt(rescored["information_date"]).all():
        raise RuntimeError("a first-release target was available at its forecast origin")
    rescored["error_ar1_first_release"] = (
        rescored["actual_first_release"] - rescored["prediction_ar1"]
    )
    rescored["error_candidate_first_release"] = (
        rescored["actual_first_release"] - rescored["prediction_candidate"]
    )
    rescored["absolute_error_ar1_first_release"] = rescored[
        "error_ar1_first_release"
    ].abs()
    rescored["absolute_error_candidate_first_release"] = rescored[
        "error_candidate_first_release"
    ].abs()
    rescored["candidate_minus_ar1_first_release"] = (
        rescored["absolute_error_candidate_first_release"]
        - rescored["absolute_error_ar1_first_release"]
    )
    output_columns = [
        "target_quarter", "information_date", "region", "geographic_match", "series_id",
        "first_release_date", "first_vintage_date", "actual_first_release",
        "actual_latest_vintage", "prediction_ar1", "prediction_candidate",
        "error_ar1_first_release", "error_candidate_first_release",
        "absolute_error_ar1_first_release", "absolute_error_candidate_first_release",
        "candidate_minus_ar1_first_release", "candidate_model_id", "backtest_id",
    ]
    rescored[output_columns].sort_values(["target_quarter", "region"]).to_csv(
        BACKTEST_PATH, index=False
    )
    backtest_comparisons = []
    for region, group in rescored.groupby("region"):
        ar1_mae = float(group["absolute_error_ar1_first_release"].mean())
        candidate_mae = float(group["absolute_error_candidate_first_release"].mean())
        backtest_comparisons.append({
            "region": region,
            "geographic_match": group["geographic_match"].iloc[0],
            "observations": int(len(group)),
            "evaluation_start": group["target_quarter"].min().date().isoformat(),
            "evaluation_end": group["target_quarter"].max().date().isoformat(),
            "ar1_mae": ar1_mae,
            "candidate_mae": candidate_mae,
            "relative_mae_improvement_percent": (
                100.0 * (ar1_mae - candidate_mae) / ar1_mae if ar1_mae else None
            ),
            "candidate_mae_win": candidate_mae < ar1_mae,
        })
    first_release_backtest = {
        "schema_version": "1.0",
        "candidate_model_id": selected_model_id,
        "target_vintage": "first_release",
        "vintage_quality": "true_vintage",
        "selection_use": "sensitivity_only_frozen_model_no_retuning",
        "rows": int(len(rescored)),
        "exact_match_rows": int(rescored["geographic_match"].eq("exact").sum()),
        "proxy_rows": int(rescored["geographic_match"].eq("proxy").sum()),
        "comparisons": backtest_comparisons,
        "aggregate_emitted": False,
        "aggregate_blocker": (
            "A seven-region first-release PPP target is unavailable; partial regional "
            "vintages cannot be mixed with reconstructed targets."
        ),
    }
    BACKTEST_SUMMARY_PATH.write_text(
        json.dumps(first_release_backtest, indent=2, sort_keys=True) + "\n"
    )

    coverage = {}
    for region, group in frame.groupby("region"):
        spec = catalog["series"][region]
        coverage[region] = {
            "series_id": spec["series_id"],
            "observations": int(len(group)),
            "first_quarter": group["target_quarter"].min().date().isoformat(),
            "last_quarter": group["target_quarter"].max().date().isoformat(),
            "last_release_date": group["release_date"].max().date().isoformat(),
            "geographic_match": spec["geographic_match"],
            "caveat": spec.get("caveat"),
        }
    exact_regions = sorted(
        region for region, item in coverage.items() if item["geographic_match"] == "exact"
    )
    status = {
        "schema_version": "1.0",
        "information_date": snapshot["information_date"],
        "fetched_at": snapshot["fetched_at"],
        "connector": catalog["connector"],
        "provider_verification": catalog["provider_verification"],
        "source": catalog["source"],
        "vintage_mode": catalog["vintage_mode"],
        "vintage_quality": catalog["vintage_quality"],
        "observation_count": int(len(frame)),
        "covered_regions": sorted(coverage),
        "exact_match_regions": exact_regions,
        "proxy_regions": sorted(set(coverage) - set(exact_regions)),
        "unavailable_regions": catalog["unavailable_regions"],
        "complete_seven_region_target": set(coverage) == set(REQUIRED_REGIONS),
        "eligible_for_ppp_aggregate_scoring": False,
        "coverage": coverage,
        "first_release_backtest": first_release_backtest,
        "snapshot_sha256": file_sha256(SNAPSHOT_PATH),
        "catalog_sha256": file_sha256(CATALOG_PATH),
        "publication_note": (
            "True ALFRED first releases are now stored for three exact regional blocks "
            "and one separately identified EA19 proxy. No mixed-vintage PPP aggregate is emitted."
        ),
        "remaining_blocker": (
            "Provider-attested first releases remain unavailable for China and the two "
            "derived residual blocks."
        ),
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    regional_status_path = JSON / "regional_model_status.json"
    regional_status = json.loads(regional_status_path.read_text())
    regional_status["regional_first_release_targets"] = {
        "vintage_quality": "true_vintage",
        "covered_regions": status["covered_regions"],
        "exact_match_regions": status["exact_match_regions"],
        "proxy_regions": status["proxy_regions"],
        "unavailable_regions": sorted(status["unavailable_regions"]),
        "observation_count": status["observation_count"],
        "eligible_for_ppp_aggregate_scoring": False,
        "first_release_backtest_rows": first_release_backtest["rows"],
        "selection_use": first_release_backtest["selection_use"],
    }
    blocker = status["remaining_blocker"]
    regional_status["publication_blockers"] = [
        item for item in regional_status["publication_blockers"]
        if "Provider-attested first releases" not in item
    ]
    regional_status["publication_blockers"].append(blocker)
    regional_status_path.write_text(
        json.dumps(regional_status, indent=2, sort_keys=True) + "\n"
    )
    return frame, status


if __name__ == "__main__":
    _, result = build_vintage_targets()
    print(json.dumps(result, indent=2, sort_keys=True))
