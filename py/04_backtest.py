"""Matched-origin hybrid as-of evaluation and model governance.

The checked-in snapshot has no archived first-release GDP vintages. It is
therefore evaluated honestly as a release-lag-reconstructed/latest-target
sensitivity exercise and cannot declare a production winner. The same harness
will automatically become eligible for first-release scoring when those rows
are loaded into the as-of store.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data_contracts import AsOfStore, estimate_type_for, horizon_months
from model_lib import (
    ELASTIC_NET_MODEL_ID,
    STATIC_PCA_MODEL_ID,
    affine_target_prediction,
    fit_elastic_net,
    fit_static_pca_bridge,
)
from paths import CSV, DATA, JSON


TARGET_ID = "gdp_growth_saar"
MIN_TRAIN_QUARTERS = 20
RUN_ID = "hybrid-asof-development-v2"
with (JSON / "run_config.json").open() as _config_handle:
    RUN_CONFIG = json.load(_config_handle)


def rmse(error) -> float:
    return float(np.sqrt(np.mean(np.asarray(error, dtype=float) ** 2)))


def metrics(frame: pd.DataFrame, error_col: str, lower80=None, upper80=None, lower95=None, upper95=None) -> dict:
    error = frame[error_col].dropna()
    out = {
        "n": int(len(error)),
        "rmse": rmse(error),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "median_absolute_error": float(np.median(np.abs(error))),
        "directional_accuracy": float(np.mean(np.sign(frame.loc[error.index, "actual"]) == np.sign(frame.loc[error.index, error_col.replace("_err", "_pred")]))) if error_col.replace("_err", "_pred") in frame else None,
    }
    if lower80 and lower80 in frame:
        valid = frame[["actual", lower80, upper80]].dropna()
        out["coverage_80"] = float(((valid["actual"] >= valid[lower80]) & (valid["actual"] <= valid[upper80])).mean()) if len(valid) else None
    if lower95 and lower95 in frame:
        valid = frame[["actual", lower95, upper95]].dropna()
        out["coverage_95"] = float(((valid["actual"] >= valid[lower95]) & (valid["actual"] <= valid[upper95])).mean()) if len(valid) else None
    return out


def primary_bucket_rmse(frame: pd.DataFrame, pred_col: str) -> float:
    bucket_scores = []
    for _, group in frame.dropna(subset=[pred_col]).groupby("estimate_type"):
        bucket_scores.append(rmse(group["actual"] - group[pred_col]))
    return float(np.mean(bucket_scores)) if bucket_scores else float("nan")


def moving_block_loss_difference(frame, candidate_col, benchmark_col, block=8, draws=1000, seed=20260821):
    clean = frame[["actual", candidate_col, benchmark_col]].dropna()
    if len(clean) < block * 2:
        return {"lower_95": None, "upper_95": None, "winner_frequency": None, "draws": 0}
    diff = (clean["actual"] - clean[candidate_col]) ** 2 - (clean["actual"] - clean[benchmark_col]) ** 2
    values = diff.to_numpy()
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(values) - block + 1)
    results = []
    for _ in range(draws):
        pieces = []
        while sum(len(piece) for piece in pieces) < len(values):
            start = int(rng.choice(starts))
            pieces.append(values[start:start + block])
        results.append(float(np.mean(np.concatenate(pieces)[:len(values)])))
    return {
        "lower_95": float(np.quantile(results, 0.025)),
        "upper_95": float(np.quantile(results, 0.975)),
        "winner_frequency": float(np.mean(np.asarray(results) < 0)),
        "draws": draws,
    }


def ar1_benchmark(train: pd.Series, target_q: pd.Timestamp) -> float:
    values = train.values.astype(float)
    if len(values) < 3:
        return float(np.mean(values))
    mean = float(np.mean(values))
    centered = values - mean
    denom = float(np.sum(centered[:-1] ** 2))
    phi = float(np.clip(np.sum(centered[1:] * centered[:-1]) / denom, -0.98, 0.98)) if denom else 0.0
    last_q = train.index[-1]
    steps = max(1, (target_q.year - last_q.year) * 4 + target_q.quarter - last_q.quarter)
    return mean + (phi**steps) * (values[-1] - mean)


def direct_bridge_benchmark(panel, train_gdp, target_q, information_date):
    pmi_candidate = next(
        (c for c in ("pmi", "pmi_cli_proxy", "pmi_spliced_legacy") if c in panel),
        None,
    )
    cols = [c for c in (pmi_candidate, "ip") if c is not None and c in panel]
    if not cols:
        return float(train_gdp.mean())
    q = panel[cols].resample("QS").mean()
    common = train_gdp.index.intersection(q.index)
    X, y = q.loc[common], train_gdp.loc[common]
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    z = scaler.fit_transform(imputer.fit_transform(X))
    model = Ridge(alpha=1.0).fit(z, y.values)
    params = {
        "mu": dict(zip(cols, scaler.mean_)), "sd": dict(zip(cols, scaler.scale_)),
        "impute": dict(zip(cols, imputer.statistics_)), "const": float(model.intercept_),
        "effective_weights": dict(zip(cols, model.coef_)),
        "interval_width_80": np.nan, "interval_width_95": np.nan,
    }
    return affine_target_prediction(panel, cols, params, target_q, information_date)["prediction"]


def evaluation_pairs(targets: pd.DatetimeIndex) -> dict[pd.Timestamp, list[pd.Timestamp]]:
    pairs = defaultdict(list)
    for target_q in targets:
        start = target_q - pd.DateOffset(months=6)
        release_proxy = target_q + pd.offsets.QuarterEnd(startingMonth=3) + pd.Timedelta(days=60)
        for origin in pd.date_range(start, release_proxy - pd.Timedelta(days=1), freq="M"):
            pairs[pd.Timestamp(origin)].append(pd.Timestamp(target_q))
    return dict(sorted(pairs.items()))


def run(quick: bool = False) -> tuple[pd.DataFrame, dict, dict]:
    store_path = DATA / "asof.sqlite"
    if not store_path.exists():
        from importlib import import_module
        import_module("01b_build_asof_store").build_store()
    with (JSON / "series_catalog.json").open() as handle:
        catalog = json.load(handle)
    panel_cols = [c for c in pd.read_csv(CSV / "panel_monthly.csv", nrows=1).columns if c != "Unnamed: 0"]

    with AsOfStore(store_path) as store:
        latest_actual = store.latest_target(TARGET_ID, "latest_revised")
        first_release = store.latest_target(TARGET_ID, "first_release")
        targets = latest_actual.index[MIN_TRAIN_QUARTERS:]
        pairs = evaluation_pairs(targets)
        if quick:
            pairs = dict(list(pairs.items())[-24:])

        records = []
        for count, (origin, target_list) in enumerate(pairs.items(), start=1):
            panel = store.panel_asof(origin, panel_cols)
            train_gdp = store.target_asof(origin, TARGET_ID, "latest_revised")
            if len(train_gdp) < MIN_TRAIN_QUARTERS or panel.empty:
                continue
            try:
                static_fit = fit_static_pca_bridge(panel, train_gdp, panel_cols)
                elastic_fit = fit_elastic_net(
                    panel, train_gdp, panel_cols,
                    alphas=np.logspace(-3, 1, 6) if quick else np.logspace(-3, 1, 12),
                    l1_ratios=(0.1, 0.9) if quick else (0.1, 0.5, 0.9),
                )
            except ValueError as exc:
                if "quarterly targets are required" in str(exc):
                    continue
                raise
            for target_q in target_list:
                if target_q not in latest_actual.index:
                    continue
                static = affine_target_prediction(panel, panel_cols, static_fit["params"], target_q, origin)
                elastic = affine_target_prediction(panel, panel_cols, elastic_fit["params"], target_q, origin)
                estimate_type = estimate_type_for(origin, target_q)
                actual = float(latest_actual.loc[target_q])
                row = {
                    "run_id": RUN_ID,
                    "information_date": origin.date().isoformat(),
                    "target_quarter": target_q.date().isoformat(),
                    "estimate_type": estimate_type,
                    "horizon_months": horizon_months(origin, target_q),
                    "vintage_quality": "release_lag_reconstruction",
                    "target_vintage": "latest_revised",
                    "actual": actual,
                    "static_pca_pred": static["prediction"],
                    "elastic_net_pred": elastic["prediction"],
                    "static_pca_lower_80": static["lower_80"], "static_pca_upper_80": static["upper_80"],
                    "static_pca_lower_95": static["lower_95"], "static_pca_upper_95": static["upper_95"],
                    "elastic_net_lower_80": elastic["lower_80"], "elastic_net_upper_80": elastic["upper_80"],
                    "elastic_net_lower_95": elastic["lower_95"], "elastic_net_upper_95": elastic["upper_95"],
                    "months_available_by_series": json.dumps(elastic["months_available_by_series"], sort_keys=True),
                    "coverage_ratio": elastic["coverage_ratio"],
                    "expanding_mean_pred": float(train_gdp.mean()),
                    "trailing_mean_pred": float(train_gdp.tail(20).mean()),
                    "ar1_pred": ar1_benchmark(train_gdp, target_q),
                    "activity_bridge_pred": direct_bridge_benchmark(panel, train_gdp, target_q, origin),
                    "training_quarters": int(len(train_gdp)),
                    "fold_configuration": json.dumps({"outer": "monthly_expanding_origin", "inner": "time_series_split_fold_local"}, sort_keys=True),
                }
                records.append(row)
            if count % 24 == 0:
                print(f"evaluated {count}/{len(pairs)} information dates")

    report = pd.DataFrame(records)
    if report.empty:
        raise RuntimeError("matched-origin evaluation produced no records")
    prediction_columns = [
        "static_pca_pred", "elastic_net_pred", "expanding_mean_pred",
        "trailing_mean_pred", "ar1_pred", "activity_bridge_pred",
    ]
    for column in prediction_columns:
        report[column.replace("_pred", "_err")] = report["actual"] - report[column]

    summaries = {}
    for column in prediction_columns:
        error_col = column.replace("_pred", "_err")
        prefix = column.replace("_pred", "")
        summaries[prefix] = {
            "overall": metrics(
                report, error_col,
                f"{prefix}_lower_80", f"{prefix}_upper_80",
                f"{prefix}_lower_95", f"{prefix}_upper_95",
            ),
            "primary_equal_bucket_rmse": primary_bucket_rmse(report, column),
            "by_estimate_type": {
                estimate_type: metrics(group, error_col)
                for estimate_type, group in report.groupby("estimate_type")
            },
        }
    benchmark_names = ["expanding_mean", "trailing_mean", "ar1", "activity_bridge"]
    best_benchmark = min(benchmark_names, key=lambda name: summaries[name]["primary_equal_bucket_rmse"])
    comparisons = {
        model: moving_block_loss_difference(report, f"{model}_pred", f"{best_benchmark}_pred")
        for model in ("static_pca", "elastic_net")
    }
    model_score = {
        STATIC_PCA_MODEL_ID: summaries["static_pca"]["primary_equal_bucket_rmse"],
        ELASTIC_NET_MODEL_ID: summaries["elastic_net"]["primary_equal_bucket_rmse"],
    }
    research_candidate = min(model_score, key=model_score.get)
    first_release_available = not first_release.empty
    qualifying = [
        model for model, prefix in ((STATIC_PCA_MODEL_ID, "static_pca"), (ELASTIC_NET_MODEL_ID, "elastic_net"))
        if first_release_available and comparisons[prefix]["upper_95"] is not None and comparisons[prefix]["upper_95"] < 0
    ]
    champion = min(qualifying, key=model_score.get) if qualifying else None
    summary = {
        "schema_version": "2.0",
        "run_id": RUN_ID,
        "evidence_status": "development_only",
        "primary_target": "first_release",
        "evaluated_target": "latest_revised_sensitivity",
        "first_release_available": first_release_available,
        "vintage_quality": "release_lag_reconstruction",
        "winner": champion,
        "qualifying_champion": champion,
        "research_candidate": research_candidate,
        "best_naive_benchmark": best_benchmark,
        "model_summaries": summaries,
        "paired_block_bootstrap": comparisons,
        "stress_results_role": "secondary_diagnostic_only",
        "notes": [
            "Historical model choices contaminated the record; this is development evidence.",
            "No production winner is permitted without archived first-release targets and the prospective gate.",
        ],
    }
    registry = {
        "schema_version": "2.0",
        "selection_status": "development_only",
        "display_model": research_candidate,
        "production_model": champion,
        "models": {
            STATIC_PCA_MODEL_ID: {
                "state": "shadow" if research_candidate == STATIC_PCA_MODEL_ID else "development",
                "role": "research_candidate" if research_candidate == STATIC_PCA_MODEL_ID else "benchmark",
                "validated": False,
                "specification_frozen_on": RUN_CONFIG["information_date"] if research_candidate == STATIC_PCA_MODEL_ID else None,
                "prospective_start_quarter": RUN_CONFIG["shadow_start_quarter"] if research_candidate == STATIC_PCA_MODEL_ID else None,
                "required_first_release_quarters": RUN_CONFIG["shadow_required_quarters"],
                "completed_first_release_quarters": 0,
            },
            ELASTIC_NET_MODEL_ID: {
                "state": "shadow" if research_candidate == ELASTIC_NET_MODEL_ID else "development",
                "role": "research_candidate" if research_candidate == ELASTIC_NET_MODEL_ID else "challenger",
                "validated": False,
                "specification_frozen_on": RUN_CONFIG["information_date"] if research_candidate == ELASTIC_NET_MODEL_ID else None,
                "prospective_start_quarter": RUN_CONFIG["shadow_start_quarter"] if research_candidate == ELASTIC_NET_MODEL_ID else None,
                "required_first_release_quarters": RUN_CONFIG["shadow_required_quarters"], "completed_first_release_quarters": 0,
            },
            "dynamic_factor_mq_v1": {"state": "development", "role": "ragged_edge_candidate", "validated": False},
            "regional_ppp_aggregate_v1": {"state": "development", "role": "bottom_up_candidate", "validated": False},
        },
        "publication_gate": {
            "asof_filtering": True,
            "target_provenance": True,
            "beats_benchmark_with_uncertainty": champion is not None,
            "interval_coverage_reported": True,
            "prospective_quarters_complete": False,
            "passed": False,
        },
    }
    return report, summary, registry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="evaluate only the latest 24 origins on a smaller inner grid")
    args = parser.parse_args()
    report, summary, registry = run(quick=args.quick)
    report.to_csv(CSV / "backtest_report.csv", index=False)
    with (JSON / "backtest_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (JSON / "model_registry.json").open("w") as handle:
        json.dump(registry, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "records": len(report),
        "research_candidate": summary["research_candidate"],
        "qualifying_champion": summary["qualifying_champion"],
        "best_naive_benchmark": summary["best_naive_benchmark"],
    }, indent=2))


if __name__ == "__main__":
    main()
