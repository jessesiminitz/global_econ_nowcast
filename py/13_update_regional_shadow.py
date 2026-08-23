"""Freeze and score the prospective regional model comparison."""
from __future__ import annotations

import json

import pandas as pd

from data_contracts import file_sha256
from paths import CSV, JSON, ROOT
from regional_model import REQUIRED_REGIONS
from regional_shadow import (
    append_available_scores,
    append_immutable_snapshots,
    complete_ppp_actuals,
    make_snapshot_rows,
)


SNAPSHOT_PATH = CSV / "regional_shadow_forecasts.csv"
SCORE_PATH = CSV / "regional_shadow_scores.csv"
STATUS_PATH = JSON / "regional_shadow_status.json"


def _role_rows(
    path,
    *,
    model_role: str,
    information_date: str,
    prediction_column: str = "prediction",
    model_column: str = "model_id",
) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["target_quarter"])
    frame = frame.rename(columns={prediction_column: "prediction", model_column: "model_id"})
    return make_snapshot_rows(
        frame[["target_quarter", "model_id", "prediction"]],
        information_date=information_date,
        model_role=model_role,
        forecast_source=str(path.relative_to(ROOT)),
        source_sha256=file_sha256(path),
    )


def main() -> None:
    run_config = json.loads((JSON / "run_config.json").read_text())
    information_date = run_config["information_date"]
    comparison_path = CSV / "regional_activity_comparison.csv"
    selected_path = CSV / "regional_activity_bottom_up_forecasts.csv"
    ar1_path = CSV / "regional_bottom_up_forecasts.csv"

    top_down = _role_rows(
        comparison_path,
        model_role="top_down",
        information_date=information_date,
        prediction_column="top_down_prediction",
        model_column="top_down_model_id",
    )
    selected = _role_rows(
        selected_path,
        model_role="regional_selected",
        information_date=information_date,
    )
    ar1 = _role_rows(
        ar1_path,
        model_role="regional_ar1",
        information_date=information_date,
    )
    shared_quarters = set(top_down["target_quarter"])
    shared_quarters &= set(selected["target_quarter"])
    shared_quarters &= set(ar1["target_quarter"])
    if not shared_quarters:
        raise RuntimeError("no common forecast quarters for regional shadow comparison")
    candidates = pd.concat([
        frame[frame["target_quarter"].isin(shared_quarters)]
        for frame in (top_down, selected, ar1)
    ], ignore_index=True)
    snapshots = append_immutable_snapshots(SNAPSHOT_PATH, candidates)

    targets = pd.read_csv(CSV / "regional_gdp_growth.csv", parse_dates=["target_quarter"])
    weights = pd.read_csv(CSV / "regional_ppp_weights.csv", parse_dates=["target_quarter"])
    actuals = complete_ppp_actuals(targets, weights, required_regions=set(REQUIRED_REGIONS))
    scores = append_available_scores(
        SCORE_PATH,
        snapshots,
        actuals,
        actual_snapshot_date=information_date,
    )

    roles = ["top_down", "regional_selected", "regional_ar1"]
    complete_score_counts = scores.groupby("target_quarter")["model_role"].nunique()
    completed_quarters = sorted(complete_score_counts[complete_score_counts == len(roles)].index)
    frozen_quarters = sorted(snapshots["target_quarter"].unique())
    pending_quarters = [quarter for quarter in frozen_quarters if quarter not in completed_quarters]
    required_quarters = int(run_config["shadow_required_quarters"])
    minimum_completion_target_quarter = (
        pd.Timestamp(min(frozen_quarters))
        + pd.DateOffset(months=3 * (required_quarters - 1))
    ).date().isoformat()
    selected_model = snapshots.loc[
        snapshots["model_role"] == "regional_selected", "model_id"
    ].iloc[0]
    status = {
        "schema_version": "1.0",
        "information_date": information_date,
        "state": "shadow_monitoring",
        "methodology_frozen_on": snapshots["information_date"].min(),
        "prospective_start_quarter": min(frozen_quarters),
        "required_complete_quarters": required_quarters,
        "completed_complete_quarters": len(completed_quarters),
        "validated": len(completed_quarters) >= required_quarters,
        "calendar_bound": True,
        "minimum_completion_target_quarter": minimum_completion_target_quarter,
        "frozen_target_quarters": frozen_quarters,
        "completed_target_quarters": completed_quarters,
        "pending_target_quarters": pending_quarters,
        "model_roles": roles,
        "selected_regional_model_id": selected_model,
        "frozen_forecast_rows": int(len(snapshots)),
        "score_rows": int(len(scores)),
        "forecast_rule": (
            "The first forecast observed for each target-quarter/model-role pair is frozen; "
            "later updates cannot replace it. Only quarters shared by all three roles enter."
        ),
        "scoring_rule": (
            "Score once when all seven regional GDP blocks first appear in this pipeline; "
            "the saved actual is never revised."
        ),
        "target_vintage_caveat": (
            "This captures the first complete regional aggregate observed by this pipeline, "
            "not provider-attested archived first-release vintages."
        ),
        "publication_blocker": (
            f"regional prospective shadow test incomplete: {len(completed_quarters)}/"
            f"{required_quarters} complete quarters"
        ),
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    regional_status_path = JSON / "regional_model_status.json"
    regional_status = json.loads(regional_status_path.read_text())
    regional_status["regional_prospective_shadow"] = {
        "state": status["state"],
        "methodology_frozen_on": status["methodology_frozen_on"],
        "prospective_start_quarter": status["prospective_start_quarter"],
        "required_complete_quarters": required_quarters,
        "completed_complete_quarters": len(completed_quarters),
        "validated": status["validated"],
    }
    regional_status["publication_blockers"] = [
        blocker for blocker in regional_status["publication_blockers"]
        if "prospective confirmation" not in blocker
        and "regional prospective shadow test" not in blocker
    ]
    if not status["validated"]:
        regional_status["publication_blockers"].append(status["publication_blocker"])
    regional_status_path.write_text(
        json.dumps(regional_status, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
