"""Evaluate a policy-rate extension without changing the frozen regional model."""
from __future__ import annotations

import json

import pandas as pd

from paths import CSV, JSON
from regional_model import (
    regional_multi_indicator_backtest,
    summarize_multi_indicator_candidates,
    summarize_regional_backtest,
)


MODEL_ID = "regional_cli_ip_retail_policy_rate_development_v3"
REGIONAL_PATH = CSV / "regional_financial_backtest.csv"
AGGREGATE_PATH = CSV / "regional_financial_backtest_aggregate.csv"
SUMMARY_PATH = JSON / "regional_financial_backtest_summary.json"


def main() -> None:
    catalog = json.loads((JSON / "regional_catalog.json").read_text())
    selected_model_id = json.loads(
        (JSON / "regional_activity_backtest_summary.json").read_text()
    )["selected_model_id"]
    spec = catalog["multi_indicator_blocks"]
    selected_features = spec["candidate_specs"][selected_model_id]
    feature_types = [*selected_features, "financial_conditions"]
    targets = pd.read_csv(CSV / "regional_gdp_growth.csv", parse_dates=["target_quarter"])
    weights = pd.read_csv(CSV / "regional_ppp_weights.csv", parse_dates=["target_quarter"])
    activity = pd.read_csv(
        CSV / "regional_activity_panel.csv",
        parse_dates=["reference_month", "release_date"],
    )
    financial = pd.read_csv(
        CSV / "regional_financial_panel.csv",
        parse_dates=["reference_month", "release_date"],
    )
    indicators = pd.concat([activity, financial], ignore_index=True)
    regional, aggregate = regional_multi_indicator_backtest(
        targets,
        indicators,
        weights,
        model_id=MODEL_ID,
        feature_types=feature_types,
        ridge_penalty=float(spec["ridge_penalty"]),
        ar1_blend_weight=float(spec["ar1_blend_weight"]),
    )
    summary = summarize_multi_indicator_candidates(regional, aggregate)
    candidate = summary["candidate_summaries"][0]
    base_regional = pd.read_csv(
        CSV / "regional_activity_backtest.csv", parse_dates=["target_quarter"]
    )
    base_regional = base_regional[
        base_regional["candidate_model_id"] == selected_model_id
    ]
    base_aggregate = pd.read_csv(
        CSV / "regional_activity_backtest_aggregate.csv", parse_dates=["target_quarter"]
    )
    base_aggregate = base_aggregate[
        base_aggregate["candidate_model_id"] == selected_model_id
    ]

    def nested_frame(base: pd.DataFrame, challenger: pd.DataFrame, keys: list) -> pd.DataFrame:
        left = base[[*keys, "actual", "prediction_candidate"]].rename(
            columns={"prediction_candidate": "prediction_ar1"}
        )
        right = challenger[[*keys, "prediction_candidate"]].rename(
            columns={"prediction_candidate": "prediction_cli_bridge"}
        )
        nested = left.merge(right, on=keys, validate="one_to_one")
        nested["absolute_error_ar1"] = (
            nested["actual"] - nested["prediction_ar1"]
        ).abs()
        nested["absolute_error_cli_bridge"] = (
            nested["actual"] - nested["prediction_cli_bridge"]
        ).abs()
        nested["squared_error_ar1"] = (
            nested["actual"] - nested["prediction_ar1"]
        ) ** 2
        nested["squared_error_cli_bridge"] = (
            nested["actual"] - nested["prediction_cli_bridge"]
        ) ** 2
        return nested

    nested_regional = nested_frame(
        base_regional, regional, ["target_quarter", "region"]
    )
    nested_aggregate = nested_frame(
        base_aggregate, aggregate, ["target_quarter"]
    )
    nested = summarize_regional_backtest(nested_regional, nested_aggregate)
    nested_comparisons = []
    for item in nested["comparisons"]:
        nested_comparisons.append({
            "scope": item["scope"],
            "observations": item["observations"],
            "base_model_mae": item["ar1_mae"],
            "challenger_mae": item["cli_bridge_mae"],
            "base_model_rmse": item["ar1_rmse"],
            "challenger_rmse": item["cli_bridge_rmse"],
            "relative_mae_improvement_percent": item["relative_mae_improvement_percent"],
            "challenger_mae_win": item["cli_bridge_mae_win"],
        })
    nested_gate = nested["promotion_gate"]
    confidence = nested_gate["criteria"]["aggregate_loss_improvement_95pct_confidence"]
    confidence["actual_mean_challenger_minus_base"] = confidence.pop(
        "actual_mean_cli_minus_ar1"
    )
    nested_gate["decision"] = (
        "development gate passed; hold out of frozen cohort"
        if nested_gate["passed"] else "retain selected regional model"
    )
    regional.to_csv(REGIONAL_PATH, index=False)
    aggregate.to_csv(AGGREGATE_PATH, index=False)
    output = {
        "schema_version": "1.0",
        "candidate_model_id": MODEL_ID,
        "feature_types": feature_types,
        "base_selected_model_id": selected_model_id,
        "evaluation_quarters": candidate["evaluation_quarters"],
        "evaluation_start": candidate["evaluation_start"],
        "evaluation_end": candidate["evaluation_end"],
        "comparisons": nested_comparisons,
        "development_gate": nested_gate,
        "ar1_reference_comparisons": candidate["comparisons"],
        "governance": {
            "selection_use": "nested_development_challenger_only",
            "selected_model_changed": False,
            "frozen_shadow_forecasts_changed": False,
            "promotion_rule": (
                "Do not promote during the active prospective shadow cohort, even if the "
                "development gate passes."
            ),
            "data_caveat": (
                "BIS policy rates are latest vintage with a conservative 45-day reconstructed "
                "release lag; they are a monetary-policy proxy, not a complete financial-conditions index."
            ),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
