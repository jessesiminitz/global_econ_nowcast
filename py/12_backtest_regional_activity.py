"""Backtest nested shrunk regional activity candidates and emit current forecasts."""
from __future__ import annotations

import json

import pandas as pd

from paths import CSV, JSON
from regional_model import (
    aggregate_regional_nowcasts,
    regional_multi_indicator_backtest,
    regional_multi_indicator_forecasts,
    summarize_multi_indicator_candidates,
)


CATALOG_PATH = JSON / "regional_catalog.json"
PANEL_PATH = CSV / "regional_activity_panel.csv"
TARGET_PATH = CSV / "regional_gdp_growth.csv"
WEIGHT_PATH = CSV / "regional_ppp_weights.csv"
BENCHMARK_PATH = CSV / "regional_benchmark_forecasts.csv"
REGIONAL_BACKTEST_PATH = CSV / "regional_activity_backtest.csv"
AGGREGATE_BACKTEST_PATH = CSV / "regional_activity_backtest_aggregate.csv"
SUMMARY_PATH = JSON / "regional_activity_backtest_summary.json"
FORECAST_PATH = CSV / "regional_activity_forecasts.csv"
BOTTOM_UP_PATH = CSV / "regional_activity_bottom_up_forecasts.csv"
COMPARISON_PATH = CSV / "regional_activity_comparison.csv"
STATUS_PATH = JSON / "regional_model_status.json"


def main() -> None:
    with CATALOG_PATH.open() as handle:
        catalog = json.load(handle)
    spec = catalog["multi_indicator_blocks"]
    targets = pd.read_csv(TARGET_PATH, parse_dates=["target_quarter"])
    weights = pd.read_csv(WEIGHT_PATH, parse_dates=["target_quarter"])
    panel = pd.read_csv(PANEL_PATH, parse_dates=["reference_month", "release_date"])
    regional_outputs = []
    aggregate_outputs = []
    for model_id, feature_types in spec["candidate_specs"].items():
        regional, aggregate = regional_multi_indicator_backtest(
            targets,
            panel,
            weights,
            model_id=model_id,
            feature_types=feature_types,
            ridge_penalty=float(spec["ridge_penalty"]),
            ar1_blend_weight=float(spec["ar1_blend_weight"]),
        )
        regional_outputs.append(regional)
        aggregate_outputs.append(aggregate)
    regional_backtest = pd.concat(regional_outputs, ignore_index=True)
    aggregate_backtest = pd.concat(aggregate_outputs, ignore_index=True)
    summary = summarize_multi_indicator_candidates(regional_backtest, aggregate_backtest)
    regional_backtest.to_csv(REGIONAL_BACKTEST_PATH, index=False)
    aggregate_backtest.to_csv(AGGREGATE_BACKTEST_PATH, index=False)
    with SUMMARY_PATH.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    selected_model_id = summary["selected_model_id"]
    feature_types = spec["candidate_specs"][selected_model_id]
    forecast_quarters = pd.read_csv(BENCHMARK_PATH, parse_dates=["target_quarter"])[
        "target_quarter"
    ].drop_duplicates().sort_values()
    information_date = pd.Timestamp(json.loads((JSON / "run_config.json").read_text())["information_date"])
    forecasts = regional_multi_indicator_forecasts(
        targets,
        panel,
        forecast_quarters,
        information_date,
        model_id=selected_model_id,
        feature_types=feature_types,
        ridge_penalty=float(spec["ridge_penalty"]),
        ar1_blend_weight=float(spec["ar1_blend_weight"]),
    )
    forecasts.to_csv(FORECAST_PATH, index=False)
    bottom_up = aggregate_regional_nowcasts(
        forecasts,
        weights,
        model_id=f"{selected_model_id}_ppp",
    )
    bottom_up.to_csv(BOTTOM_UP_PATH, index=False)
    top_down = pd.read_csv(CSV / "regional_comparison.csv", parse_dates=["target_quarter"])[[
        "target_quarter", "top_down_prediction", "top_down_lower_80", "top_down_upper_80",
        "top_down_model_id", "estimate_type",
    ]]
    selected_bottom_up = bottom_up.rename(columns={
        "prediction": "bottom_up_prediction",
        "lower_80": "bottom_up_lower_80",
        "upper_80": "bottom_up_upper_80",
        "model_id": "bottom_up_model_id",
    })
    comparison = top_down.merge(
        selected_bottom_up, on="target_quarter", how="inner", validate="one_to_one"
    )
    comparison["signed_difference"] = (
        comparison["top_down_prediction"] - comparison["bottom_up_prediction"]
    )
    comparison["architecture_disagreement"] = comparison["signed_difference"].abs()
    contributions = forecasts.merge(
        weights[["target_quarter", "region", "ppp_weight"]],
        on=["target_quarter", "region"], validate="one_to_one",
    )
    contributions["contribution"] = contributions["prediction"] * contributions["ppp_weight"]
    wide = contributions.pivot(
        index="target_quarter", columns="region", values="contribution"
    ).rename(columns=lambda name: f"{name}_contribution").reset_index()
    comparison = comparison.merge(wide, on="target_quarter", how="left", validate="one_to_one")
    comparison.to_csv(COMPARISON_PATH, index=False)

    with STATUS_PATH.open() as handle:
        status = json.load(handle)
    aggregate_metrics = {
        item["candidate_model_id"]: next(
            comparison
            for comparison in item["comparisons"]
            if comparison["scope"] == "ppp_aggregate"
        )
        for item in summary["candidate_summaries"]
    }
    selected_gate = summary["selected_promotion_gate"]
    status["regional_multi_indicator_candidate"] = {
        "selected_model_id": selected_model_id,
        "feature_types": feature_types,
        "candidate_count": len(spec["candidate_specs"]),
        "evaluation_quarters": int(aggregate_backtest["target_quarter"].nunique()),
        "matched_origin_backtest_complete": True,
        "aggregate_metrics": aggregate_metrics,
        "promotion_gate": selected_gate,
        "promoted": bool(selected_gate["passed"]),
        "displayed_regional_model_id": (
            selected_model_id if selected_gate["passed"] else "regional_ar1_ppp_benchmark_v1"
        ),
        "ridge_penalty": float(spec["ridge_penalty"]),
        "ar1_blend_weight": float(spec["ar1_blend_weight"]),
        "forecast_rows": int(len(forecasts)),
        "bottom_up_rows": int(len(bottom_up)),
        "selection_caveat": summary["selection_caveat"],
    }
    if selected_gate["passed"]:
        status["note"] = (
            f"The orange regional forecast segment uses promoted development candidate "
            f"{selected_model_id}; historical values remain observed regional GDP contributions. "
            "Latest-vintage targets and reconstructed release lags still prevent production use."
        )
    status["publication_blockers"] = [
        blocker for blocker in status["publication_blockers"]
        if "regional CLI bridge fails" not in blocker
        and "regional multi-indicator" not in blocker
    ]
    if not selected_gate["passed"]:
        status["publication_blockers"].insert(
            0, "regional multi-indicator challenger fails the matched-origin promotion gate"
        )
    status["publication_blockers"].append(
        "regional multi-indicator model selection requires prospective confirmation"
    )
    with STATUS_PATH.open("w") as handle:
        json.dump(status, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "selected_model_id": selected_model_id,
        "selected_promotion_gate": selected_gate,
        "aggregate_metrics": aggregate_metrics,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
