"""Governed model implementations shared by estimation and evaluation.

``static_pca_bridge_v1`` is an honestly named ridge-regularized static PCA
benchmark. ``elastic_net_raw_v2`` uses raw quarterly indicators with every
learned transform fitted inside each time-ordered validation fold.
``dynamic_factor_mq_v1`` is a genuine mixed-frequency state-space model.
"""
from __future__ import annotations

import json
import warnings
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from data_contracts import estimate_type_for, horizon_months


STATIC_PCA_MODEL_ID = "static_pca_bridge_v1"
ELASTIC_NET_MODEL_ID = "elastic_net_raw_v2"
DYNAMIC_FACTOR_MODEL_ID = "dynamic_factor_mq_v1"
MODEL_SCHEMA_VERSION = "2.0"

STATIC_PCA_N_FACTORS = 3
STATIC_PCA_RIDGE_ALPHA = 20.0
ELASTIC_L1_RATIOS = (0.1, 0.5, 0.9)
ELASTIC_ALPHAS = tuple(np.logspace(-3, 1, 12))
MIN_MODEL_QUARTERS = 20
TREND_WINDOW_QUARTERS = 20  # used by the trailing-mean benchmark only


def _trailing_trend(y: np.ndarray, window: int = TREND_WINDOW_QUARTERS) -> float:
    values = np.asarray(y, dtype=float)
    return float(np.mean(values[-window:]))


def _quarterly_panel(panel: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    cols = list(cols)
    missing = [c for c in cols if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing required columns: {missing}")
    frame = panel[cols].apply(pd.to_numeric, errors="coerce").sort_index()
    return frame.resample("QS").mean()


def _training_frame(panel: pd.DataFrame, gdp: pd.Series, cols: Iterable[str]):
    quarterly = _quarterly_panel(panel, cols)
    common = gdp.dropna().index.intersection(quarterly.index).sort_values()
    if len(common) < MIN_MODEL_QUARTERS:
        raise ValueError(f"at least {MIN_MODEL_QUARTERS} quarterly targets are required")
    X = quarterly.loc[common, list(cols)].copy()
    y = pd.to_numeric(gdp.loc[common], errors="raise").astype(float)
    return X, y


def _sse_r2(y: np.ndarray, fitted: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    fitted = np.asarray(fitted, dtype=float)
    sst = float(np.sum((y - y.mean()) ** 2))
    return float("nan") if sst == 0 else 1.0 - float(np.sum((y - fitted) ** 2)) / sst


def _interval_widths(residuals: np.ndarray) -> dict:
    absolute = np.abs(np.asarray(residuals, dtype=float))
    absolute = absolute[np.isfinite(absolute)]
    if not len(absolute):
        return {"interval_width_80": float("nan"), "interval_width_95": float("nan")}
    return {
        "interval_width_80": float(np.quantile(absolute, 0.80)),
        "interval_width_95": float(np.quantile(absolute, 0.95)),
    }


def _decomposition(X, y, cols, imputer, scaler, const, effective_weights):
    z = scaler.transform(imputer.transform(X))
    fitted = const + z @ effective_weights
    out = pd.DataFrame(index=X.index, columns=cols, dtype=float)
    for i, col in enumerate(cols):
        out[col] = z[:, i] * effective_weights[i]
    out["trend"] = const
    out["fitted"] = fitted
    out["actual"] = y.values
    out["residual"] = y.values - fitted
    return out


def fit_static_pca_bridge(
    panel: pd.DataFrame,
    gdp: pd.Series,
    cols: list[str],
    n_factors: int = STATIC_PCA_N_FACTORS,
    ridge_alpha: float = STATIC_PCA_RIDGE_ALPHA,
    random_state: int = 0,
) -> dict:
    """Fit the static PCA benchmark with train-only preprocessing."""
    X, y = _training_frame(panel, gdp, cols)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    z = scaler.fit_transform(imputer.fit_transform(X))
    k = max(1, min(int(n_factors), len(cols), len(X) - 2))
    pca = PCA(n_components=k, random_state=random_state)
    factors = pca.fit_transform(z)
    bridge = Ridge(alpha=float(ridge_alpha), fit_intercept=True)
    bridge.fit(factors, y.values)
    weights = pca.components_.T @ bridge.coef_
    const = float(bridge.intercept_)
    contrib = _decomposition(X, y, cols, imputer, scaler, const, weights)
    residuals = y.values - contrib["fitted"].values

    def predict(monthly_panel_slice: pd.DataFrame) -> pd.Series:
        q = _quarterly_panel(monthly_panel_slice, cols)
        if q.empty:
            return pd.Series(dtype=float)
        values = bridge.predict(pca.transform(scaler.transform(imputer.transform(q))))
        return pd.Series(values, index=q.index, name="prediction")

    params = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_id": STATIC_PCA_MODEL_ID,
        "model_version": "1",
        "feature_representation": "static_pca",
        "n_factors": k,
        "ridge_alpha": float(ridge_alpha),
        "var_explained": float(np.sum(pca.explained_variance_ratio_)),
        "r2": _sse_r2(y.values, contrib["fitted"].values),
        "mu": dict(zip(cols, scaler.mean_.astype(float))),
        "sd": dict(zip(cols, scaler.scale_.astype(float))),
        "impute": dict(zip(cols, imputer.statistics_.astype(float))),
        "const": const,
        "alpha": const,
        "beta": bridge.coef_.astype(float).tolist(),
        "weights": dict(zip(cols, weights.astype(float))),
        "effective_weights": dict(zip(cols, weights.astype(float))),
        **_interval_widths(residuals),
    }
    return {"contrib": contrib, "params": params, "predict": predict}


def _elastic_cv(X, y, random_state, alphas, l1_ratios):
    n_splits = max(2, min(5, len(X) // 10))
    splits = list(TimeSeriesSplit(n_splits=n_splits).split(X))
    candidates = []
    fold_means = {}
    for l1_ratio in l1_ratios:
        for alpha in alphas:
            fold_mse, scaler_means = [], []
            for train_idx, valid_idx in splits:
                X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
                y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
                imputer = SimpleImputer(strategy="median")
                scaler = StandardScaler()
                z_train = scaler.fit_transform(imputer.fit_transform(X_train))
                z_valid = scaler.transform(imputer.transform(X_valid))
                estimator = ElasticNet(
                    alpha=float(alpha), l1_ratio=float(l1_ratio), fit_intercept=True,
                    max_iter=30000, random_state=random_state,
                )
                estimator.fit(z_train, y_train.values)
                fold_mse.append(float(np.mean((y_valid.values - estimator.predict(z_valid)) ** 2)))
                scaler_means.append(scaler.mean_.astype(float).tolist())
            row = {
                "alpha": float(alpha), "l1_ratio": float(l1_ratio), "fold_mse": fold_mse,
                "mean_mse": float(np.mean(fold_mse)),
                "se_mse": float(np.std(fold_mse, ddof=1) / np.sqrt(len(fold_mse))) if len(fold_mse) > 1 else 0.0,
            }
            candidates.append(row)
            fold_means[(float(alpha), float(l1_ratio))] = scaler_means
    best = min(candidates, key=lambda row: row["mean_mse"])
    threshold = best["mean_mse"] + best["se_mse"]
    eligible = [row for row in candidates if row["mean_mse"] <= threshold]
    chosen = max(eligible, key=lambda row: (row["alpha"], row["l1_ratio"]))
    diagnostics = {
        "n_splits": n_splits,
        "selection_rule": "largest_alpha_within_one_standard_error",
        "best_mean_mse": best["mean_mse"],
        "one_se_threshold": threshold,
        "candidates": candidates,
        "fold_preprocessing": "fit_on_training_fold_only",
        "fold_scaler_means": fold_means[(chosen["alpha"], chosen["l1_ratio"])],
    }
    return chosen["alpha"], chosen["l1_ratio"], diagnostics


def fit_elastic_net(
    panel: pd.DataFrame,
    gdp: pd.Series,
    cols: list[str],
    random_state: int = 0,
    alphas: Iterable[float] = ELASTIC_ALPHAS,
    l1_ratios: Iterable[float] = ELASTIC_L1_RATIOS,
) -> dict:
    """Fit raw-indicator elastic net with fold-local learned transforms."""
    X, y = _training_frame(panel, gdp, cols)
    alpha, l1_ratio, cv = _elastic_cv(X, y, random_state, alphas, l1_ratios)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    z = scaler.fit_transform(imputer.fit_transform(X))
    estimator = ElasticNet(
        alpha=alpha, l1_ratio=l1_ratio, fit_intercept=True,
        max_iter=30000, random_state=random_state,
    )
    estimator.fit(z, y.values)
    weights = estimator.coef_.astype(float)
    const = float(estimator.intercept_)
    contrib = _decomposition(X, y, cols, imputer, scaler, const, weights)
    residuals = y.values - contrib["fitted"].values

    def predict(monthly_panel_slice: pd.DataFrame) -> pd.Series:
        q = _quarterly_panel(monthly_panel_slice, cols)
        if q.empty:
            return pd.Series(dtype=float)
        values = estimator.predict(scaler.transform(imputer.transform(q)))
        return pd.Series(values, index=q.index, name="prediction")

    params = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_id": ELASTIC_NET_MODEL_ID,
        "model_version": "2",
        "feature_representation": "raw_quarterly_indicators_only",
        "pca_features": 0,
        "alpha_enet": float(alpha),
        "l1_ratio_enet": float(l1_ratio),
        "r2": _sse_r2(y.values, contrib["fitted"].values),
        "mu": dict(zip(cols, scaler.mean_.astype(float))),
        "sd": dict(zip(cols, scaler.scale_.astype(float))),
        "impute": dict(zip(cols, imputer.statistics_.astype(float))),
        "const": const,
        "intercept": const,
        "weights": dict(zip(cols, weights)),
        "effective_weights": dict(zip(cols, weights)),
        "cv": cv,
        **_interval_widths(residuals),
    }
    return {"contrib": contrib, "params": params, "predict": predict}


def fit_dynamic_factor_mq(
    panel: pd.DataFrame,
    gdp: pd.Series,
    cols: list[str],
    n_factors: int = 1,
    idiosyncratic_ar1: bool = True,
    maxiter: int = 200,
) -> dict:
    """Fit a true mixed-frequency ragged-edge state-space DFM."""
    try:
        from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("dynamic_factor_mq_v1 requires the pinned statsmodels dependency") from exc
    monthly = panel[cols].apply(pd.to_numeric, errors="coerce").sort_index().asfreq("MS")
    constant_cols = monthly.std(skipna=True)[lambda values: values < 1e-10].index.tolist()
    if constant_cols:
        monthly = monthly.drop(columns=constant_cols)
    if monthly.shape[1] < 2:
        raise ValueError("mixed-frequency factor model requires at least two non-constant monthly series")
    monthly.index = monthly.index.to_period("M")
    quarterly = pd.to_numeric(gdp, errors="coerce").dropna().sort_index().to_frame("gdp_growth_saar")
    quarterly.index = quarterly.index.to_period("Q")
    quarterly = quarterly[quarterly.index >= monthly.index.min().asfreq("Q")]
    if len(quarterly) < MIN_MODEL_QUARTERS:
        raise ValueError(f"at least {MIN_MODEL_QUARTERS} quarterly targets are required")
    model = DynamicFactorMQ(
        monthly, endog_quarterly=quarterly, factors=max(1, min(int(n_factors), 3)),
        factor_orders=1, idiosyncratic_ar1=bool(idiosyncratic_ar1), standardize=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(maxiter=maxiter, disp=False)
    params = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_id": DYNAMIC_FACTOR_MODEL_ID,
        "model_version": "1",
        "n_factors": int(n_factors),
        "factor_order": 1,
        "idiosyncratic_ar1": bool(idiosyncratic_ar1),
        "converged": bool(result.mle_retvals.get("converged", True)),
        "state_space_missing_data": True,
        "modeled_monthly_series": monthly.columns.tolist(),
        "dropped_constant_series": constant_cols,
    }
    return {"params": params, "result": result, "news": result.news}


def _ar_projected_z(panel, col, target_q, mu, sd, impute):
    quarterly = panel[col].resample("QS").mean().sort_index()
    hist = quarterly[quarterly.index < target_q].dropna()
    if hist.empty:
        return float((impute - mu) / sd)
    z = ((hist.values - mu) / sd).astype(float)
    denom = float(np.sum(z[:-1] ** 2)) if len(z) > 1 else 0.0
    phi = float(np.clip(np.sum(z[1:] * z[:-1]) / denom, -0.98, 0.98)) if denom > 0 else 0.0
    last_q = hist.index[-1]
    steps = max(1, (target_q.year - last_q.year) * 4 + target_q.quarter - last_q.quarter)
    return float((phi**steps) * z[-1])


def affine_target_prediction(panel, cols, params, target_quarter, information_date):
    """Predict one target quarter using only months present at the origin."""
    target_q, info = pd.Timestamp(target_quarter), pd.Timestamp(information_date)
    q_end = target_q + pd.offsets.QuarterEnd(startingMonth=3)
    available = panel.loc[(panel.index >= target_q) & (panel.index <= min(info, q_end)), cols]
    months = {col: int(available[col].notna().sum()) for col in cols}
    z_values = {}
    for col in cols:
        values = available[col].dropna()
        if len(values):
            z_values[col] = (float(values.mean()) - params["mu"][col]) / params["sd"][col]
        else:
            z_values[col] = _ar_projected_z(
                panel.loc[:info], col, target_q, params["mu"][col], params["sd"][col], params["impute"][col]
            )
    contribution = {col: params["effective_weights"][col] * z_values[col] for col in cols}
    prediction = float(params["const"] + sum(contribution.values()))
    if not np.isfinite(prediction):
        raise FloatingPointError("model produced a non-finite prediction")
    width80, width95 = params.get("interval_width_80", np.nan), params.get("interval_width_95", np.nan)
    return {
        "prediction": prediction,
        "contribution": contribution,
        "months_available_by_series": months,
        "coverage_ratio": float(sum(months.values()) / (3 * len(cols))),
        "lower_80": prediction - width80 if np.isfinite(width80) else None,
        "upper_80": prediction + width80 if np.isfinite(width80) else None,
        "lower_95": prediction - width95 if np.isfinite(width95) else None,
        "upper_95": prediction + width95 if np.isfinite(width95) else None,
        "anomaly_flag": False,
    }


def forecast_quarters(
    panel: pd.DataFrame,
    gdp: pd.Series,
    cols: list[str],
    mu: Optional[dict] = None,
    sd: Optional[dict] = None,
    const: Optional[float] = None,
    effective_weights: Optional[dict] = None,
    n_ahead: int = 4,
    *,
    params: Optional[dict] = None,
    information_date: Optional[pd.Timestamp] = None,
    vintage_quality: str = "release_lag_reconstruction",
    target_vintage: str = "latest_revised",
) -> pd.DataFrame:
    """Extend an affine model with explicit horizon and coverage metadata."""
    if params is None:
        if any(value is None for value in (mu, sd, const, effective_weights)):
            raise ValueError("params or the complete legacy affine parameter set is required")
        params = {
            "mu": mu, "sd": sd, "impute": mu, "const": const,
            "effective_weights": effective_weights,
            "interval_width_80": np.nan, "interval_width_95": np.nan,
            "model_id": "legacy_affine_model",
        }
    info = pd.Timestamp(information_date or pd.Timestamp.today()).normalize()
    last_target = pd.Timestamp(gdp.dropna().index.max())
    targets = pd.date_range(last_target + pd.DateOffset(months=3), periods=n_ahead, freq="QS")
    rows = []
    for target_q in targets:
        pred = affine_target_prediction(panel, cols, params, target_q, info)
        estimate_type = estimate_type_for(info, target_q)
        row = {col: pred["contribution"][col] for col in cols}
        row.update({
            "trend": float(params["const"]), "fitted": pred["prediction"],
            "prediction": pred["prediction"], "actual": np.nan, "residual": np.nan,
            "estimate_type": estimate_type, "is_forecast": True,
            "information_date": info.date().isoformat(),
            "horizon_months": horizon_months(info, target_q),
            "months_available_by_series": json.dumps(pred["months_available_by_series"], sort_keys=True),
            "coverage_ratio": pred["coverage_ratio"], "vintage_quality": vintage_quality,
            "target_vintage": target_vintage, "lower_80": pred["lower_80"],
            "upper_80": pred["upper_80"], "lower_95": pred["lower_95"],
            "upper_95": pred["upper_95"], "anomaly_flag": pred["anomaly_flag"],
            "model_id": params.get("model_id", "unknown"),
        })
        rows.append(pd.Series(row, name=target_q))
    return pd.DataFrame(rows)


def fit_dfm(*args, **kwargs):
    """Temporary legacy alias; emitted outputs never use the old DFM label."""
    warnings.warn(
        "fit_dfm is deprecated; use fit_static_pca_bridge",
        DeprecationWarning,
        stacklevel=2,
    )
    return fit_static_pca_bridge(*args, **kwargs)
