"""Evaluate a credit/market-stress extension against the selected regional model."""
from __future__ import annotations

import json

import pandas as pd

from paths import CSV, JSON
from regional_model import (
    regional_multi_indicator_backtest,
    summarize_multi_indicator_candidates,
    summarize_regional_backtest,
)


MODEL_ID = "regional_cli_ip_retail_credit_market_development_v4"
REGIONAL_PATH = CSV / "regional_credit_market_backtest.csv"
AGGREGATE_PATH = CSV / "regional_credit_market_backtest_aggregate.csv"
SUMMARY_PATH = JSON / "regional_credit_market_backtest_summary.json"


def _nested_summary(base: pd.DataFrame, challenger: pd.DataFrame, keys: list) -> pd.DataFrame:
    left = base[[*keys, "actual", "prediction_candidate"]].rename(
        columns={"prediction_candidate": "prediction_ar1"}
    )
    right = challenger[[*keys, "prediction_candidate"]].rename(
        columns={"prediction_candidate": "prediction_cli_bridge"}
    )
    nested = left.merge(right, on=keys, validate="one_to_one")
    nested["absolute_error_ar1"] = (nested["actual"] - nested["prediction_ar1"]).abs()
    nested["absolute_error_cli_bridge"] = (
        nested["actual"] - nested["prediction_cli_bridge"]
    ).abs()
    nested["squared_error_ar1"] = (nested["actual"] - nested["prediction_ar1"]) ** 2
    nested["squared_error_cli_bridge"] = (
        nested["actual"] - nested["prediction_cli_bridge"]
    ) ** 2
    return nested


def main() -> None:
    catalog = json.loads((JSON / "regional_catalog.json").read_text())
    activity_summary = json.loads(
        (JSON / "regional_activity_backtest_summary.json").read_text()
    )
    selected_model_id = activity_summary["selected_model_id"]
    spec = catalog["multi_indicator_blocks"]
    feature_types = [*spec["candidate_specs"][selected_model_id], "financial_conditions"]
    targets = pd.read_csv(CSV / "regional_gdp_growth.csv", parse_dates=["target_quarter"])
    weights = pd.read_csv(CSV / "regional_ppp_weights.csv", parse_dates=["target_quarter"])
    activity = pd.read_csv(
        CSV / "regional_activity_panel.csv", parse_dates=["reference_month", "release_date"]
    )
    financial = pd.read_csv(
        CSV / "regional_credit_market_panel.csv",
        parse_dates=["reference_month", "release_date"],
    )
    regional, aggregate = regional_multi_indicator_backtest(
        targets,
        pd.concat([activity, financial], ignore_index=True),
        weights,
        model_id=MODEL_ID,
        feature_types=feature_types,
        ridge_penalty=float(spec["ridge_penalty"]),
        ar1_blend_weight=float(spec["ar1_blend_weight"]),
    )
    candidate = summarize_multi_indicator_candidates(regional, aggregate)[
        "candidate_summaries"
    ][0]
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
    nested = summarize_regional_backtest(
        _nested_summary(base_regional, regional, ["target_quarter", "region"]),
        _nested_summary(base_aggregate, aggregate, ["target_quarter"]),
    )
    comparisons = [{
        "scope": item["scope"],
        "observations": item["observations"],
        "base_model_mae": item["ar1_mae"],
        "challenger_mae": item["cli_bridge_mae"],
        "base_model_rmse": item["ar1_rmse"],
        "challenger_rmse": item["cli_bridge_rmse"],
        "relative_mae_improvement_percent": item["relative_mae_improvement_percent"],
        "challenger_mae_win": item["cli_bridge_mae_win"],
    } for item in nested["comparisons"]]
    gate = nested["promotion_gate"]
    confidence = gate["criteria"]["aggregate_loss_improvement_95pct_confidence"]
    confidence["actual_mean_challenger_minus_base"] = confidence.pop(
        "actual_mean_cli_minus_ar1"
    )
    gate["decision"] = (
        "development gate passed; hold out of frozen cohort"
        if gate["passed"] else "retain selected regional model"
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
        "comparisons": comparisons,
        "development_gate": gate,
        "ar1_reference_comparisons": candidate["comparisons"],
        "governance": {
            "selection_use": "nested_development_challenger_only",
            "selected_model_changed": False,
            "frozen_shadow_forecasts_changed": False,
            "promotion_rule": "Do not promote during the active prospective cohort.",
            "data_caveat": (
                "Market observations are contemporaneous and latest-vintage. Regional "
                "credit assignments include explicitly documented geographic proxies."
            ),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    financial_catalog_path = JSON / "regional_financial_conditions_catalog.json"
    financial_catalog = json.loads(financial_catalog_path.read_text())
    financial_catalog["broader_challenger"] = {
        "status": "evaluated_and_rejected",
        "model_id": MODEL_ID,
        "dimensions": ["corporate_credit_spread", "market_volatility"],
        "aggregate_relative_mae_improvement_percent": next(
            item["relative_mae_improvement_percent"]
            for item in comparisons if item["scope"] == "ppp_aggregate"
        ),
        "regional_wins": sum(
            item["challenger_mae_win"] for item in comparisons
            if item["scope"] != "ppp_aggregate"
        ),
        "development_gate_passed": gate["passed"],
        "decision": gate["decision"],
        "selected_model_changed": False,
        "frozen_shadow_forecasts_changed": False,
    }
    financial_catalog_path.write_text(
        json.dumps(financial_catalog, indent=2, sort_keys=True) + "\n"
    )
    regional_status_path = JSON / "regional_model_status.json"
    regional_status = json.loads(regional_status_path.read_text())
    regional_status["regional_credit_market_challenger"] = {
        "model_id": MODEL_ID,
        "development_gate_passed": gate["passed"],
        "comparisons": comparisons,
        "selected_model_changed": False,
        "frozen_shadow_forecasts_changed": False,
    }
    regional_status_path.write_text(
        json.dumps(regional_status, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
