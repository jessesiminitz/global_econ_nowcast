"""Run the governed matched-origin regional CLI-versus-AR(1) evaluation."""
from __future__ import annotations

import json

import pandas as pd

from paths import CSV, JSON
from regional_model import regional_matched_origin_backtest, summarize_regional_backtest


TARGET_PATH = CSV / "regional_gdp_growth.csv"
WEIGHT_PATH = CSV / "regional_ppp_weights.csv"
INDICATOR_PATH = CSV / "regional_indicator_panel.csv"
REGIONAL_BACKTEST_PATH = CSV / "regional_backtest.csv"
AGGREGATE_BACKTEST_PATH = CSV / "regional_backtest_aggregate.csv"
SUMMARY_PATH = JSON / "regional_backtest_summary.json"
STATUS_PATH = JSON / "regional_model_status.json"


def main() -> None:
    targets = pd.read_csv(TARGET_PATH, parse_dates=["target_quarter"])
    weights = pd.read_csv(WEIGHT_PATH, parse_dates=["target_quarter"])
    indicators = pd.read_csv(
        INDICATOR_PATH, parse_dates=["reference_month", "release_date"]
    )
    regional, aggregate = regional_matched_origin_backtest(
        targets,
        indicators,
        weights,
        evaluation_start="2021-01-01",
        target_lag_quarters=2,
        origin_days_after_quarter_start=44,
    )
    summary = summarize_regional_backtest(regional, aggregate)
    regional.to_csv(REGIONAL_BACKTEST_PATH, index=False)
    aggregate.to_csv(AGGREGATE_BACKTEST_PATH, index=False)
    with SUMMARY_PATH.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    with STATUS_PATH.open() as handle:
        status = json.load(handle)
    candidate = status["regional_indicator_candidate"]
    candidate.update({
        "matched_origin_backtest_complete": True,
        "backtest_id": summary["backtest_id"],
        "evaluation_quarters": summary["evaluation_quarters"],
        "evaluation_start": summary["evaluation_start"],
        "evaluation_end": summary["evaluation_end"],
        "promoted": bool(summary["promotion_gate"]["passed"]),
        "reason": summary["promotion_gate"]["decision"],
        "aggregate_relative_mae_improvement_percent": next(
            item["relative_mae_improvement_percent"]
            for item in summary["comparisons"]
            if item["scope"] == "ppp_aggregate"
        ),
    })
    status["publication_blockers"] = [
        (
            "regional CLI bridge fails the matched-origin promotion gate"
            if "regional" in blocker.lower() and "matched-origin" in blocker.lower()
            else blocker
        )
        for blocker in status["publication_blockers"]
    ]
    with STATUS_PATH.open("w") as handle:
        json.dump(status, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "regional_rows": int(len(regional)),
        "aggregate_rows": int(len(aggregate)),
        "promotion_gate": summary["promotion_gate"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
