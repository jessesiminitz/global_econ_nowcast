"""Evaluate causal smoothing of the already-SA global trade and IP signals.

This is a governed sensitivity only. It does not replace the production panel
or silently change ``static_pca_bridge_v1``. Each smoother receives a distinct
model ID and is evaluated at the same reconstructed monthly information sets
as the existing top-down backtest.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from data_contracts import AsOfStore, estimate_type_for
from model_lib import affine_target_prediction, fit_static_pca_bridge, forecast_quarters
from paths import CSV, DATA, JSON


TARGET_ID = "gdp_growth_saar"
MIN_TRAIN_QUARTERS = 20
OUTPUT_CSV = CSV / "trade_ip_smoothing_sensitivity.csv"
OUTPUT_JSON = JSON / "trade_ip_smoothing_sensitivity.json"
VARIANTS = {
    "current_3m_saar": {
        "model_id": "static_pca_bridge_v1",
        "method": "none",
        "transform": "existing_3m_saar",
    },
    "trailing_2m_mean": {
        "model_id": "static_pca_bridge_trade_ip_ma2_sensitivity_v1",
        "method": "rolling_mean",
        "window_months": 2,
        "transform": "causal_trailing_2m_mean_of_3m_saar",
    },
    "trailing_3m_mean": {
        "model_id": "static_pca_bridge_trade_ip_ma3_sensitivity_v1",
        "method": "rolling_mean",
        "window_months": 3,
        "transform": "causal_trailing_3m_mean_of_3m_saar",
    },
    "trailing_6m_mean": {
        "model_id": "static_pca_bridge_trade_ip_ma6_sensitivity_v1",
        "method": "rolling_mean",
        "window_months": 6,
        "transform": "causal_trailing_6m_mean_of_3m_saar",
    },
    "ewma_alpha_0_7": {
        "model_id": "static_pca_bridge_trade_ip_ewma70_sensitivity_v1",
        "method": "ewma",
        "alpha": 0.7,
        "transform": "causal_ewma_alpha_0_7_of_3m_saar",
    },
}


def smooth_trade_ip(panel: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Apply a backward-looking smoother while preserving ragged-edge missingness."""
    frame = panel.copy()
    method = spec["method"]
    if method == "none":
        return frame
    for column in ("trade", "ip"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if method == "rolling_mean":
            window = int(spec["window_months"])
            smoothed = values.rolling(window, min_periods=window).mean()
        elif method == "ewma":
            smoothed = values.ewm(alpha=float(spec["alpha"]), adjust=False).mean()
        else:
            raise ValueError(f"unsupported smoothing method: {method}")
        frame[column] = smoothed.where(values.notna())
    return frame


def evaluation_pairs(targets: pd.DatetimeIndex) -> dict:
    pairs = defaultdict(list)
    for target_quarter in targets:
        start = target_quarter - pd.DateOffset(months=6)
        release_proxy = (
            target_quarter
            + pd.offsets.QuarterEnd(startingMonth=3)
            + pd.Timedelta(days=60)
        )
        for origin in pd.date_range(start, release_proxy - pd.Timedelta(days=1), freq="M"):
            pairs[pd.Timestamp(origin)].append(pd.Timestamp(target_quarter))
    return dict(sorted(pairs.items()))


def error_summary(frame: pd.DataFrame) -> dict:
    error = frame["actual"] - frame["prediction"]
    by_type = {}
    bucket_rmse = []
    for estimate_type, group in frame.groupby("estimate_type", sort=True):
        group_error = group["actual"] - group["prediction"]
        rmse = float(np.sqrt(np.mean(group_error ** 2)))
        bucket_rmse.append(rmse)
        by_type[estimate_type] = {
            "n": int(len(group)),
            "mae": float(group_error.abs().mean()),
            "rmse": rmse,
            "bias": float(group_error.mean()),
        }
    return {
        "n": int(len(frame)),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(error.mean()),
        "primary_equal_bucket_rmse": float(np.mean(bucket_rmse)),
        "by_estimate_type": by_type,
    }


def moving_block_squared_loss_comparison(
    frame: pd.DataFrame,
    variant: str,
    *,
    block: int = 8,
    draws: int = 1000,
    seed: int = 20260903,
) -> dict:
    """Bootstrap variant-minus-current squared loss using contiguous blocks."""
    difference = (
        (frame["actual"] - frame[variant]) ** 2
        - (frame["actual"] - frame["current_3m_saar"]) ** 2
    ).to_numpy(dtype=float)
    if len(difference) < block * 2:
        return {"mean": None, "confidence_interval_95": [None, None], "draws": 0}
    starts = np.arange(0, len(difference) - block + 1)
    rng = np.random.default_rng(seed)
    bootstrapped = []
    for _ in range(draws):
        pieces = []
        while sum(len(piece) for piece in pieces) < len(difference):
            start = int(rng.choice(starts))
            pieces.append(difference[start:start + block])
        bootstrapped.append(float(np.mean(np.concatenate(pieces)[:len(difference)])))
    return {
        "mean": float(np.mean(difference)),
        "confidence_interval_95": [
            float(np.quantile(bootstrapped, 0.025)),
            float(np.quantile(bootstrapped, 0.975)),
        ],
        "probability_variant_loss_is_lower": float(
            np.mean(np.asarray(bootstrapped) < 0)
        ),
        "draws": draws,
        "block_rows": block,
    }


def main() -> None:
    run_config = json.loads((JSON / "run_config.json").read_text())
    information_date = pd.Timestamp(run_config["information_date"])
    latest_panel = pd.read_csv(CSV / "panel_monthly.csv", index_col=0, parse_dates=True)
    gdp = pd.read_csv(CSV / "gdp_quarterly.csv", index_col=0, parse_dates=True).iloc[:, 0]
    columns = list(latest_panel.columns)
    if not {"trade", "ip"}.issubset(columns):
        raise RuntimeError("trade/IP smoothing sensitivity requires both panel series")

    forecast_rows = []
    volatility_rows = []
    for variant, spec in VARIANTS.items():
        panel = smooth_trade_ip(latest_panel, spec)
        fit = fit_static_pca_bridge(panel, gdp, columns)
        forecast = forecast_quarters(
            panel,
            gdp,
            columns,
            params=fit["params"],
            n_ahead=4,
            information_date=information_date,
        )
        for quarter, row in forecast.iterrows():
            forecast_rows.append({
                "target_quarter": quarter,
                "variant": variant,
                "model_id": spec["model_id"],
                "transform": spec["transform"],
                "prediction": float(row["fitted"]),
                "in_sample_r2": float(fit["params"]["r2"]),
            })
        recent = panel.loc["2015-01-01":]
        for series in ("trade", "ip"):
            volatility_rows.append({
                "variant": variant,
                "series": series,
                "monthly_standard_deviation": float(recent[series].std()),
                "monthly_change_standard_deviation": float(recent[series].diff().std()),
            })

    forecast_frame = pd.DataFrame(forecast_rows)
    current = forecast_frame[forecast_frame["variant"] == "current_3m_saar"][[
        "target_quarter", "prediction"
    ]].rename(columns={"prediction": "current_prediction"})
    forecast_frame = forecast_frame.merge(
        current, on="target_quarter", how="left", validate="many_to_one"
    )
    forecast_frame["impact_vs_current_pp"] = (
        forecast_frame["prediction"] - forecast_frame["current_prediction"]
    )
    forecast_frame.to_csv(OUTPUT_CSV, index=False)

    backtest_rows = []
    with AsOfStore(DATA / "asof.sqlite") as store:
        latest_actual = store.latest_target(TARGET_ID, "latest_revised")
        targets = latest_actual.index[MIN_TRAIN_QUARTERS:]
        pairs = evaluation_pairs(targets)
        for count, (origin, target_quarters) in enumerate(pairs.items(), start=1):
            raw_panel = store.panel_asof(origin, columns)
            train_gdp = store.target_asof(origin, TARGET_ID, "latest_revised")
            if len(train_gdp) < MIN_TRAIN_QUARTERS or raw_panel.empty:
                continue
            try:
                fits = {
                    variant: fit_static_pca_bridge(
                        smooth_trade_ip(raw_panel, spec),
                        train_gdp,
                        columns,
                    )
                    for variant, spec in VARIANTS.items()
                }
            except ValueError as exc:
                if "quarterly targets are required" in str(exc):
                    continue
                raise
            for target_quarter in target_quarters:
                if target_quarter not in latest_actual.index:
                    continue
                for variant, spec in VARIANTS.items():
                    panel = smooth_trade_ip(raw_panel, spec)
                    result = affine_target_prediction(
                        panel,
                        columns,
                        fits[variant]["params"],
                        target_quarter,
                        origin,
                    )
                    backtest_rows.append({
                        "information_date": origin,
                        "target_quarter": target_quarter,
                        "estimate_type": estimate_type_for(origin, target_quarter),
                        "variant": variant,
                        "actual": float(latest_actual.loc[target_quarter]),
                        "prediction": float(result["prediction"]),
                    })
            if count % 36 == 0:
                print(f"evaluated {count}/{len(pairs)} smoothing information dates")

    backtest = pd.DataFrame(backtest_rows)
    if backtest.empty:
        raise RuntimeError("trade/IP smoothing sensitivity produced no backtest rows")
    summaries = {
        variant: error_summary(group)
        for variant, group in backtest.groupby("variant", sort=True)
    }
    keys = ["information_date", "target_quarter", "estimate_type", "actual"]
    wide = backtest.pivot(index=keys, columns="variant", values="prediction").reset_index()
    current_absolute_error = (wide["actual"] - wide["current_3m_saar"]).abs()
    paired = {}
    for variant in VARIANTS:
        if variant == "current_3m_saar":
            continue
        variant_absolute_error = (wide["actual"] - wide[variant]).abs()
        paired[variant] = {
            "mean_absolute_error_change_vs_current": float(
                (variant_absolute_error - current_absolute_error).mean()
            ),
            "relative_mae_change_percent": float(
                100.0 * (variant_absolute_error.mean() / current_absolute_error.mean() - 1.0)
            ),
            "win_rate_vs_current": float(
                (variant_absolute_error < current_absolute_error).mean()
            ),
            "squared_loss_block_bootstrap": moving_block_squared_loss_comparison(
                wide, variant
            ),
        }

    volatility = pd.DataFrame(volatility_rows)
    baseline_volatility = volatility[
        volatility["variant"] == "current_3m_saar"
    ].set_index("series")
    volatility_records = []
    for row in volatility.to_dict(orient="records"):
        baseline = baseline_volatility.loc[row["series"]]
        row["monthly_std_reduction_percent"] = float(
            100.0 * (1.0 - row["monthly_standard_deviation"]
                     / baseline["monthly_standard_deviation"])
        )
        row["monthly_change_std_reduction_percent"] = float(
            100.0 * (1.0 - row["monthly_change_standard_deviation"]
                     / baseline["monthly_change_standard_deviation"])
        )
        volatility_records.append(row)

    output = {
        "schema_version": "1.0",
        "information_date": information_date.date().isoformat(),
        "status": "sensitivity_only_not_selected",
        "source_series_are_already_seasonally_adjusted": True,
        "source_series": {
            "trade": "S001IQXM@G10",
            "ip": "S001XDG@G10",
        },
        "variants": VARIANTS,
        "volatility_since_2015": volatility_records,
        "matched_origin_backtest": summaries,
        "paired_comparison": paired,
        "current_estimates": json.loads(
            forecast_frame.assign(
                target_quarter=forecast_frame["target_quarter"].dt.strftime("%Y-%m-%d")
            ).to_json(orient="records")
        ),
        "governance": {
            "production_panel_changed": False,
            "display_model_changed": False,
            "reason": (
                "Sensitivity variants require matched-origin evidence before any distinct "
                "transformation/model ID can be selected."
            ),
        },
    }
    OUTPUT_JSON.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "forecast_impact": output["current_estimates"],
        "paired_comparison": paired,
        "backtest_primary_equal_bucket_rmse": {
            key: value["primary_equal_bucket_rmse"] for key, value in summaries.items()
        },
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
