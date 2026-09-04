import importlib
import json

import numpy as np
import pandas as pd
import pytest

import model_lib


def test_trade_ip_smoother_is_causal_and_preserves_ragged_edge():
    sensitivity = importlib.import_module("23_evaluate_trade_ip_smoothing")
    index = pd.date_range("2026-01-01", periods=5, freq="MS")
    panel = pd.DataFrame({
        "trade": [1.0, 3.0, 5.0, 7.0, np.nan],
        "ip": [2.0, 4.0, 6.0, 8.0, np.nan],
    }, index=index)
    result = sensitivity.smooth_trade_ip(
        panel, sensitivity.VARIANTS["trailing_2m_mean"]
    )
    assert result.loc[index[1], "trade"] == pytest.approx(2.0)
    assert result.loc[index[1], "ip"] == pytest.approx(3.0)
    assert pd.isna(result.loc[index[-1], "trade"])
    assert pd.isna(result.loc[index[-1], "ip"])


def test_trailing_mean_benchmark_uses_recent_window():
    y = np.array([0.0] * 40 + [10.0] * model_lib.TREND_WINDOW_QUARTERS)
    assert model_lib._trailing_trend(y) == pytest.approx(10.0)


def test_static_pca_identity_additivity_and_conventional_r2(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    result = model_lib.fit_static_pca_bridge(panel, gdp, cols)
    contrib, params = result["contrib"], result["params"]
    assert params["model_id"] == "static_pca_bridge_v1"
    assert "phi" not in params and "factor_smoothed" not in contrib
    assert np.allclose(contrib[cols].sum(axis=1) + contrib["trend"], contrib["fitted"])
    manual = 1 - np.sum((contrib["actual"] - contrib["fitted"]) ** 2) / np.sum(
        (contrib["actual"] - contrib["actual"].mean()) ** 2
    )
    assert params["r2"] == pytest.approx(manual)


def test_static_pca_predict_reproduces_training_fit(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    result = model_lib.fit_static_pca_bridge(panel, gdp, cols)
    predicted = result["predict"](panel)
    common = predicted.index.intersection(result["contrib"].index)
    assert np.allclose(predicted.loc[common], result["contrib"].loc[common, "fitted"])


def test_legacy_alias_is_explicitly_deprecated(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    with pytest.warns(DeprecationWarning):
        result = model_lib.fit_dfm(panel, gdp, cols)
    assert result["params"]["model_id"] == "static_pca_bridge_v1"


def test_elastic_net_is_raw_only_fold_safe_and_additive(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    result = model_lib.fit_elastic_net(panel, gdp, cols, alphas=(0.01, 0.1, 1.0), l1_ratios=(0.1, 0.9))
    params, contrib = result["params"], result["contrib"]
    assert params["model_id"] == "elastic_net_raw_v2"
    assert params["feature_representation"] == "raw_quarterly_indicators_only"
    assert params["pca_features"] == 0
    assert params["cv"]["fold_preprocessing"] == "fit_on_training_fold_only"
    assert len(params["cv"]["fold_scaler_means"]) == params["cv"]["n_splits"]
    assert np.allclose(contrib[cols].sum(axis=1) + contrib["trend"], contrib["fitted"])


def test_elastic_preprocessing_is_genuinely_fold_local(synthetic_panel_gdp):
    """P0-5B guard: the fold_preprocessing label must reflect real behavior.

    The first TimeSeriesSplit fold trains on the earliest slice only, so its
    scaler means must differ materially from the full-sample column means. If
    scaling/PCA ever leaked across folds (fit on the whole outer window before
    splitting), the first fold's means would collapse onto the full-sample
    means and this assertion would fail.
    """
    panel, gdp, cols = synthetic_panel_gdp
    result = model_lib.fit_elastic_net(panel, gdp, cols, alphas=(0.01, 0.1, 1.0), l1_ratios=(0.1, 0.9))
    cv = result["params"]["cv"]
    X, _ = model_lib._training_frame(panel, gdp, cols)
    full_sample_means = X.mean().to_numpy(dtype=float)
    first_fold_means = np.asarray(cv["fold_scaler_means"][0], dtype=float)
    assert first_fold_means.shape == full_sample_means.shape
    assert np.max(np.abs(first_fold_means - full_sample_means)) > 1e-6


def test_trend_window_does_not_leak_into_elastic_net(synthetic_panel_gdp, monkeypatch):
    """P0-5A regression guard: the trailing trend window is benchmark-only.

    The original defect subtracted a trailing-window mean and then let the
    intercept silently re-add the full-sample level, so the window had no real
    effect. The correct current design keeps ``TREND_WINDOW_QUARTERS`` out of
    the elastic net entirely. Changing it must leave the fitted intercept and
    predictions bit-for-bit unchanged; if a trailing correction is ever wired
    back in against this constant, this test fails.
    """
    panel, gdp, cols = synthetic_panel_gdp
    kwargs = {"alphas": (0.1,), "l1_ratios": (0.5,)}
    base = model_lib.fit_elastic_net(panel, gdp, cols, **kwargs)
    monkeypatch.setattr(model_lib, "TREND_WINDOW_QUARTERS", 4)
    perturbed = model_lib.fit_elastic_net(panel, gdp, cols, **kwargs)
    assert perturbed["params"]["intercept"] == pytest.approx(base["params"]["intercept"])
    assert np.allclose(perturbed["contrib"]["fitted"], base["contrib"]["fitted"])


def test_elastic_one_standard_error_selects_eligible_max_alpha(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    result = model_lib.fit_elastic_net(panel, gdp, cols, alphas=(0.01, 0.1, 1.0), l1_ratios=(0.1, 0.9))
    params, cv = result["params"], result["params"]["cv"]
    eligible = [row for row in cv["candidates"] if row["mean_mse"] <= cv["one_se_threshold"]]
    expected = max(eligible, key=lambda row: (row["alpha"], row["l1_ratio"]))
    assert params["alpha_enet"] == expected["alpha"]
    assert params["l1_ratio_enet"] == expected["l1_ratio"]


def test_elastic_intercept_tracks_level_shift(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    kwargs = {"alphas": (0.1,), "l1_ratios": (0.5,)}
    base = model_lib.fit_elastic_net(panel, gdp, cols, **kwargs)
    shifted = model_lib.fit_elastic_net(panel, gdp + 5.0, cols, **kwargs)
    assert shifted["params"]["intercept"] - base["params"]["intercept"] == pytest.approx(5.0)
    assert np.allclose(shifted["contrib"]["fitted"] - base["contrib"]["fitted"], 5.0)


def test_partial_quarter_prediction_reports_coverage_without_clipping(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    result = model_lib.fit_elastic_net(panel, gdp, cols, alphas=(0.1,), l1_ratios=(0.5,))
    target = gdp.index.max() + pd.DateOffset(months=3)
    partial = panel.copy()
    one_month = partial.tail(1).copy()
    one_month.index = pd.DatetimeIndex([target])
    partial = pd.concat([partial, one_month])
    pred = model_lib.affine_target_prediction(partial, cols, result["params"], target, target)
    assert pred["coverage_ratio"] == pytest.approx(1 / 3)
    assert pred["prediction"] == pytest.approx(result["params"]["const"] + sum(pred["contribution"].values()))
    assert pred["lower_95"] < pred["prediction"] < pred["upper_95"]


def test_forecast_records_have_explicit_horizon_types_and_legacy_flag(synthetic_panel_gdp):
    panel, gdp, cols = synthetic_panel_gdp
    result = model_lib.fit_static_pca_bridge(panel, gdp, cols)
    info = gdp.index.max() + pd.DateOffset(months=4)
    output = model_lib.forecast_quarters(panel, gdp, cols, params=result["params"], information_date=info)
    assert set(output["estimate_type"]).issubset({"nowcast_partial", "nowcast_complete", "forecast"})
    assert output["is_forecast"].all()
    assert output["months_available_by_series"].map(json.loads).map(dict).notna().all()
    assert np.allclose(output[cols].sum(axis=1) + output["trend"], output["fitted"])


def test_dynamic_factor_candidate_accepts_ragged_edge(synthetic_panel_gdp):
    pytest.importorskip("statsmodels")
    panel, gdp, cols = synthetic_panel_gdp
    panel = panel.copy()
    panel.loc[panel.index[-2:], cols[:2]] = np.nan
    result = model_lib.fit_dynamic_factor_mq(panel, gdp, cols, n_factors=1, maxiter=5)
    assert result["params"]["model_id"] == "dynamic_factor_mq_v1"
    assert result["params"]["state_space_missing_data"] is True
    assert np.isnan(result["result"].model.endog).any()
