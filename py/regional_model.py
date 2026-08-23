"""Bottom-up PPP aggregation contract for regional nowcast candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_REGIONS = {
    "united_states",
    "euro_area",
    "china",
    "india",
    "japan",
    "other_advanced",
    "other_emerging",
}
MODEL_ID = "regional_ppp_aggregate_v1"
BENCHMARK_MODEL_ID = "regional_ar1_ppp_benchmark_v1"
CLI_BRIDGE_MODEL_ID = "regional_cli_bridge_v1"
REGIONAL_BACKTEST_ID = "regional_cli_vs_ar1_matched_origin_v1"
MULTI_INDICATOR_BACKTEST_ID = "regional_multi_indicator_matched_origin_v2"
MIN_TARGET_QUARTERS = 20


def annualize_qoq_growth(growth_percent: pd.Series) -> pd.Series:
    """Convert ordinary quarter-on-quarter percent growth to SAAR."""
    growth = pd.to_numeric(growth_percent, errors="coerce")
    if growth.isna().any() or (growth <= -100).any():
        raise ValueError("quarterly growth must be finite and greater than -100 percent")
    return (((1 + growth / 100) ** 4 - 1) * 100).rename(growth_percent.name)


def derive_residual_growth(
    aggregate_growth_saar: pd.Series,
    component_growth_saar: pd.DataFrame,
    component_weights: pd.DataFrame,
    aggregate_weight: pd.Series,
    residual_weight: pd.Series,
) -> pd.Series:
    """Derive one mutually exclusive block from an aggregate growth identity.

    The calculation is performed in ordinary q/q growth space. All weights
    are shares of world PPP GDP, so ``aggregate_weight`` must equal the sum of
    component weights and the residual weight on every retained quarter.
    """
    aggregate = pd.to_numeric(aggregate_growth_saar, errors="coerce").rename("aggregate")
    components = component_growth_saar.apply(pd.to_numeric, errors="coerce")
    weights = component_weights.apply(pd.to_numeric, errors="coerce")
    frame = pd.concat(
        [aggregate, aggregate_weight.rename("aggregate_weight"), residual_weight.rename("residual_weight")],
        axis=1,
        join="inner",
    ).dropna()
    common = frame.index.intersection(components.dropna().index).intersection(weights.dropna().index)
    frame, components, weights = frame.loc[common], components.loc[common], weights.loc[common]
    if frame.empty:
        raise ValueError("residual-growth inputs have no common quarters")
    if list(components.columns) != list(weights.columns):
        raise ValueError("residual-growth components and weights must have matching columns")
    identity = weights.sum(axis=1) + frame["residual_weight"]
    if not np.allclose(identity, frame["aggregate_weight"], atol=1e-6):
        raise ValueError("component and residual weights do not match the aggregate weight")
    if (frame["residual_weight"] <= 0).any():
        raise ValueError("residual PPP weight must be positive")
    aggregate_qoq = (1 + frame["aggregate"] / 100) ** 0.25 - 1
    component_qoq = (1 + components / 100) ** 0.25 - 1
    residual_qoq = (
        frame["aggregate_weight"] * aggregate_qoq
        - (component_qoq * weights).sum(axis=1)
    ) / frame["residual_weight"]
    result = ((1 + residual_qoq) ** 4 - 1) * 100
    if not np.isfinite(result).all() or (result.abs() > 150).any():
        raise ValueError("derived residual GDP growth failed plausibility checks")
    return result.rename("gdp_growth_saar")


def validate_regional_targets(targets: pd.DataFrame, *, require_complete: bool = True) -> dict:
    """Validate long-form regional real-GDP growth targets.

    A partial discovery artifact may set ``require_complete=False``.  Model
    aggregation always uses the default and therefore fails closed until all
    required regions have a sufficiently long, concept-compatible target.
    """
    required = {
        "target_quarter", "region", "gdp_growth_saar", "source", "series_id",
        "seasonal_adjustment", "vintage_quality",
    }
    missing_columns = required - set(targets)
    if missing_columns:
        raise ValueError(f"regional targets missing {sorted(missing_columns)}")
    frame = targets.copy()
    frame["target_quarter"] = pd.to_datetime(frame["target_quarter"])
    frame["gdp_growth_saar"] = pd.to_numeric(frame["gdp_growth_saar"], errors="coerce")
    if frame.duplicated(["region", "target_quarter"]).any():
        raise ValueError("regional targets contain duplicate region-quarter rows")
    if frame["gdp_growth_saar"].isna().any() or not np.isfinite(frame["gdp_growth_saar"]).all():
        raise ValueError("regional targets contain missing or non-finite growth")
    if (frame["gdp_growth_saar"].abs() > 150).any():
        raise ValueError("regional GDP growth is outside the plausible validation range")
    bad_adjustment = frame[~frame["seasonal_adjustment"].astype(str).str.upper().isin({"SA", "SAAR"})]
    if not bad_adjustment.empty:
        raise ValueError("regional targets must be seasonally adjusted")
    counts = frame.groupby("region").size().astype(int).to_dict()
    too_short = {region: count for region, count in counts.items() if count < MIN_TARGET_QUARTERS}
    if too_short:
        raise ValueError(f"regional targets have insufficient history: {too_short}")
    loaded = set(counts)
    unexpected = loaded - REQUIRED_REGIONS
    if unexpected:
        raise ValueError(f"unexpected regional targets: {sorted(unexpected)}")
    missing_regions = REQUIRED_REGIONS - loaded
    if require_complete and missing_regions:
        raise ValueError(f"regional targets missing {sorted(missing_regions)}")
    return {
        "loaded_regions": sorted(loaded),
        "missing_regions": sorted(missing_regions),
        "counts_by_region": counts,
        "complete": not missing_regions,
    }


def build_grouped_ppp_weights(components: pd.DataFrame) -> pd.DataFrame:
    """Construct seven mutually exclusive regional shares from WB aggregates.

    ``oecd`` is an explicit development proxy for the advanced-economy set.
    The residual formulas preserve exhaustive world coverage and the output
    records this classification rather than presenting it as IMF membership.
    """
    required = {"world", "oecd", "united_states", "euro_area", "china", "india", "japan"}
    missing = required - set(components)
    if missing:
        raise ValueError(f"PPP components missing {sorted(missing)}")
    values = components[list(sorted(required))].apply(pd.to_numeric, errors="coerce").sort_index()
    if values.isna().any().any() or (values <= 0).any().any():
        raise ValueError("PPP components must be finite and positive")
    amounts = pd.DataFrame(index=values.index)
    amounts["united_states"] = values["united_states"]
    amounts["euro_area"] = values["euro_area"]
    amounts["china"] = values["china"]
    amounts["india"] = values["india"]
    amounts["japan"] = values["japan"]
    amounts["other_advanced"] = values["oecd"] - values["united_states"] - values["euro_area"] - values["japan"]
    amounts["other_emerging"] = values["world"] - values["oecd"] - values["china"] - values["india"]
    if (amounts <= 0).any().any():
        bad = amounts.columns[(amounts <= 0).any()].tolist()
        raise ValueError(f"derived PPP groups are non-positive: {bad}")
    shares = amounts.div(values["world"], axis=0)
    if not np.allclose(shares.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("derived PPP weights do not sum to one")
    shares.index.name = "weight_year"
    out = shares.reset_index().melt(id_vars="weight_year", var_name="region", value_name="ppp_weight")
    out["classification"] = "world_bank_oecd_proxy_v1"
    out["vintage_quality"] = "latest_vintage"
    return out.sort_values(["weight_year", "region"]).reset_index(drop=True)


def quarterly_ppp_weights(
    annual_weights: pd.DataFrame,
    target_quarters: pd.Series | pd.DatetimeIndex | list,
    *,
    lag_years: int = 2,
) -> pd.DataFrame:
    """Map annual PPP shares to quarters using only a conservative t-2 year."""
    required = {"weight_year", "region", "ppp_weight"}
    if not required.issubset(annual_weights):
        raise ValueError(f"annual PPP weights missing {sorted(required - set(annual_weights))}")
    annual = annual_weights.copy()
    annual["weight_year"] = pd.to_numeric(annual["weight_year"], errors="raise").astype(int)
    rows = []
    for quarter in pd.DatetimeIndex(pd.to_datetime(target_quarters)).sort_values().unique():
        eligible_years = annual.loc[annual["weight_year"] <= quarter.year - int(lag_years), "weight_year"]
        if eligible_years.empty:
            raise ValueError(f"no PPP weight available by conservative lag for {quarter.date()}")
        year = int(eligible_years.max())
        selected = annual[annual["weight_year"] == year]
        if set(selected["region"]) != REQUIRED_REGIONS:
            raise ValueError(f"{year}: PPP regional coverage mismatch")
        for row in selected.itertuples(index=False):
            rows.append({
                "target_quarter": quarter,
                "region": row.region,
                "ppp_weight": float(row.ppp_weight),
                "weight_reference_year": year,
                "ppp_weight_version": f"world_bank_oecd_proxy_v1_{year}",
                "availability_rule": f"latest annual value no later than t-{int(lag_years)}",
                "vintage_quality": getattr(row, "vintage_quality", "latest_vintage"),
            })
    result = pd.DataFrame(rows)
    totals = result.groupby("target_quarter")["ppp_weight"].sum()
    if not np.allclose(totals.values, 1.0, atol=1e-6):
        raise ValueError("quarterly PPP weights do not sum to one")
    return result


def regional_ar1_forecasts(
    targets: pd.DataFrame,
    target_quarters: pd.Series | pd.DatetimeIndex | list,
) -> pd.DataFrame:
    """Fit a transparent target-only AR(1) regional benchmark."""
    validate_regional_targets(targets, require_complete=False)
    requested = pd.DatetimeIndex(pd.to_datetime(target_quarters)).sort_values().unique()
    rows = []
    for region, group in targets.groupby("region"):
        series = group.set_index(pd.to_datetime(group["target_quarter"]))["gdp_growth_saar"].astype(float).sort_index()
        lagged = pd.DataFrame({"y": series.iloc[1:].values, "lag": series.iloc[:-1].values})
        design = np.column_stack([np.ones(len(lagged)), lagged["lag"].values])
        const, phi = np.linalg.lstsq(design, lagged["y"].values, rcond=None)[0]
        phi = float(np.clip(phi, -0.98, 0.98))
        residuals = lagged["y"].values - (const + phi * lagged["lag"].values)
        width80 = float(np.quantile(np.abs(residuals), 0.80))
        width95 = float(np.quantile(np.abs(residuals), 0.95))
        last_value, last_quarter = float(series.iloc[-1]), series.index[-1]
        for quarter in requested:
            steps = (quarter.year - last_quarter.year) * 4 + quarter.quarter - last_quarter.quarter
            if steps <= 0:
                prediction = float(series.get(quarter, np.nan))
                if not np.isfinite(prediction):
                    continue
            else:
                prediction = last_value
                for _ in range(steps):
                    prediction = float(const + phi * prediction)
            rows.append({
                "target_quarter": quarter,
                "region": region,
                "prediction": prediction,
                "lower_80": prediction - width80,
                "upper_80": prediction + width80,
                "lower_95": prediction - width95,
                "upper_95": prediction + width95,
                "model_id": BENCHMARK_MODEL_ID,
                "target_last_quarter": last_quarter,
                "target_horizon_quarters": max(0, steps),
            })
    return pd.DataFrame(rows).sort_values(["target_quarter", "region"]).reset_index(drop=True)


def regional_cli_bridge_forecasts(
    targets: pd.DataFrame,
    indicators: pd.DataFrame,
    target_quarters: pd.Series | pd.DatetimeIndex | list,
    information_date: pd.Timestamp,
    *,
    ridge_penalty: float = 5.0,
) -> pd.DataFrame:
    """Estimate a release-gated regional GDP bridge using lagged OECD CLI.

    The candidate is intentionally compact: regional GDP AR(1), prior-quarter
    CLI deviation from 100, and the CLI's quarterly change. It is emitted as a
    candidate only; promotion requires a matched-origin regional backtest.
    """
    validate_regional_targets(targets)
    required = {"reference_month", "release_date", "region", "member", "cli_level"}
    if not required.issubset(indicators):
        raise ValueError(f"regional indicators missing {sorted(required - set(indicators))}")
    info = pd.Timestamp(information_date).normalize()
    panel = indicators.copy()
    panel["reference_month"] = pd.to_datetime(panel["reference_month"])
    panel["release_date"] = pd.to_datetime(panel["release_date"])
    panel["cli_level"] = pd.to_numeric(panel["cli_level"], errors="coerce")
    panel = panel[(panel["release_date"] <= info) & panel["cli_level"].notna()]
    if panel.empty:
        raise ValueError("no regional indicators are available by the information date")
    requested = pd.DatetimeIndex(pd.to_datetime(target_quarters)).sort_values().unique()
    rows = []
    for region, target_group in targets.groupby("region"):
        region_panel = panel[panel["region"] == region]
        if region_panel.empty:
            raise ValueError(f"{region}: no release-gated CLI observations")
        monthly = region_panel.groupby("reference_month")["cli_level"].mean().sort_index()
        quarterly = monthly.groupby(monthly.index.to_period("Q")).mean()
        quarterly.index = quarterly.index.to_timestamp()
        target = target_group.set_index(pd.to_datetime(target_group["target_quarter"]))[
            "gdp_growth_saar"
        ].astype(float).sort_index()
        design = pd.concat({
            "y": target,
            "lag": target.shift(1),
            "cli": quarterly.shift(1),
            "cli_delta": quarterly.diff().shift(1),
        }, axis=1).dropna()
        if len(design) < MIN_TARGET_QUARTERS:
            raise ValueError(f"{region}: insufficient overlapping CLI/GDP history")
        cli_scale = max(float(design["cli"].std(ddof=0)), 0.1)
        delta_scale = max(float(design["cli_delta"].std(ddof=0)), 0.1)
        x = np.column_stack([
            np.ones(len(design)),
            design["lag"].values,
            (design["cli"].values - 100.0) / cli_scale,
            design["cli_delta"].values / delta_scale,
        ])
        penalty = np.diag([0.0, ridge_penalty, ridge_penalty, ridge_penalty])
        coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ design["y"].values)
        residuals = design["y"].values - x @ coefficients
        width80 = float(np.quantile(np.abs(residuals), 0.80))
        width95 = float(np.quantile(np.abs(residuals), 0.95))
        last_cli = float(quarterly.iloc[-1])
        prior_cli = float(quarterly.iloc[-2])
        cli_features = ((last_cli - 100.0) / cli_scale, (last_cli - prior_cli) / delta_scale)
        prediction = float(target.iloc[-1])
        last_target_quarter = target.index[-1]
        prediction_quarter = last_target_quarter
        center, scale = float(target.mean()), max(float(target.std(ddof=0)), 1.0)
        lower_clip, upper_clip = center - 4 * scale, center + 4 * scale
        for quarter in requested:
            steps = (quarter.year - last_target_quarter.year) * 4 + quarter.quarter - last_target_quarter.quarter
            if steps <= 0:
                observed = target.get(quarter, np.nan)
                if not np.isfinite(observed):
                    continue
                prediction = float(observed)
            else:
                advance = (quarter.year - prediction_quarter.year) * 4 + quarter.quarter - prediction_quarter.quarter
                for _ in range(max(0, advance)):
                    prediction = float(coefficients @ [1.0, prediction, *cli_features])
                    prediction = float(np.clip(prediction, lower_clip, upper_clip))
                prediction_quarter = quarter
            rows.append({
                "target_quarter": quarter,
                "region": region,
                "prediction": prediction,
                "lower_80": prediction - width80,
                "upper_80": prediction + width80,
                "lower_95": prediction - width95,
                "upper_95": prediction + width95,
                "model_id": CLI_BRIDGE_MODEL_ID,
                "target_last_quarter": last_target_quarter,
                "target_horizon_quarters": max(0, steps),
                "indicator_last_month": monthly.index[-1],
                "indicator_release_date": region_panel["release_date"].max(),
                "indicator_members": int(region_panel["member"].nunique()),
                "vintage_quality": "release_lag_reconstruction",
            })
    return pd.DataFrame(rows).sort_values(["target_quarter", "region"]).reset_index(drop=True)


def regional_multi_indicator_forecasts(
    targets: pd.DataFrame,
    indicators: pd.DataFrame,
    target_quarters: pd.Series | pd.DatetimeIndex | list,
    information_date: pd.Timestamp,
    *,
    model_id: str,
    feature_types: list,
    ridge_penalty: float = 20.0,
    ar1_blend_weight: float = 0.25,
    require_complete_targets: bool = True,
    require_cli: bool = True,
) -> pd.DataFrame:
    """Fit a strongly shrunk regional bridge with available activity signals.

    Missing country-indicator blocks remain missing. Each region uses CLI plus
    only the activity types present in its provider-native panel. The raw ridge
    forecast is blended toward the matched regional AR(1) forecast to limit the
    instability found in the first CLI-only candidate.
    """
    validate_regional_targets(targets, require_complete=require_complete_targets)
    required = {"reference_month", "release_date", "region", "member", "indicator", "value"}
    if not required.issubset(indicators):
        raise ValueError(f"regional activity panel missing {sorted(required - set(indicators))}")
    if require_cli and "cli" not in feature_types:
        raise ValueError("multi-indicator regional candidates must retain CLI")
    if not feature_types:
        raise ValueError("multi-indicator candidates require at least one activity feature")
    if not 0 <= float(ar1_blend_weight) <= 1:
        raise ValueError("AR(1) blend weight must be between zero and one")
    info = pd.Timestamp(information_date).normalize()
    panel = indicators.copy()
    panel["reference_month"] = pd.to_datetime(panel["reference_month"])
    panel["release_date"] = pd.to_datetime(panel["release_date"])
    panel["value"] = pd.to_numeric(panel["value"], errors="coerce")
    panel = panel[
        (panel["release_date"] <= info)
        & panel["value"].notna()
        & panel["indicator"].isin(feature_types)
    ]
    requested = pd.DatetimeIndex(pd.to_datetime(target_quarters)).sort_values().unique()
    rows = []
    for region, target_group in targets.groupby("region"):
        region_panel = panel[panel["region"] == region]
        if require_cli and region_panel[region_panel["indicator"] == "cli"].empty:
            raise ValueError(f"{region}: no release-gated CLI observations")
        monthly = region_panel.groupby(["reference_month", "indicator"])["value"].mean().unstack()
        quarterly = monthly.groupby(monthly.index.to_period("Q")).mean()
        quarterly.index = quarterly.index.to_timestamp()
        features = {}
        if "cli" in quarterly:
            features["cli_gap"] = quarterly["cli"] - 100.0
            features["cli_delta"] = quarterly["cli"].diff()
        for indicator in ["industrial_production", "retail_activity"]:
            if indicator in feature_types and indicator in quarterly:
                features[f"{indicator}_growth"] = quarterly[indicator].pct_change() * 100.0
        if "financial_conditions" in feature_types and "financial_conditions" in quarterly:
            # The provider panel supplies a sign-flipped three-month policy-rate
            # change, so positive values already represent easing. Do not apply
            # another percentage change to an interest-rate difference.
            features["financial_conditions"] = quarterly["financial_conditions"]
        feature_frame = pd.DataFrame(features).sort_index()
        target = target_group.set_index(pd.to_datetime(target_group["target_quarter"]))[
            "gdp_growth_saar"
        ].astype(float).sort_index()
        design_parts = {"y": target, "lag": target.shift(1)}
        design_parts.update({name: values.shift(1) for name, values in feature_frame.items()})
        design = pd.concat(design_parts, axis=1).dropna()
        if len(design) < MIN_TARGET_QUARTERS:
            raise ValueError(f"{region}: insufficient multi-indicator/GDP overlap")
        predictor_names = [column for column in design if column != "y"]
        means = design[predictor_names].mean()
        scales = design[predictor_names].std(ddof=0).clip(lower=0.1)
        standardized = (design[predictor_names] - means) / scales
        x = np.column_stack([np.ones(len(design)), standardized.values])
        penalty = np.diag([0.0] + [float(ridge_penalty)] * len(predictor_names))
        coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ design["y"].values)
        residuals = design["y"].values - x @ coefficients
        width80 = float(np.quantile(np.abs(residuals), 0.80))
        width95 = float(np.quantile(np.abs(residuals), 0.95))
        latest_features = feature_frame.ffill().iloc[-1].to_dict()
        last_target_quarter = target.index[-1]
        future_path = pd.date_range(
            last_target_quarter + pd.DateOffset(months=3), requested.max(), freq="QS"
        )
        ar1_path = regional_ar1_forecasts(target_group, future_path).set_index("target_quarter")
        prediction = float(target.iloc[-1])
        center, scale = float(target.mean()), max(float(target.std(ddof=0)), 1.0)
        lower_clip, upper_clip = center - 3 * scale, center + 3 * scale
        attribution_columns = {
            "lag": "attr_lagged_gdp",
            "cli_gap": "attr_cli_gap",
            "cli_delta": "attr_cli_delta",
            "industrial_production_growth": "attr_industrial_production",
            "retail_activity_growth": "attr_retail_activity",
            "financial_conditions": "attr_financial_conditions",
        }
        emitted = {}
        for quarter in future_path:
            values = {"lag": prediction}
            values.update(latest_features)
            vector = np.array([
                (float(values[name]) - float(means[name])) / float(scales[name])
                for name in predictor_names
            ])
            raw_unclipped = float(coefficients @ np.r_[1.0, vector])
            raw_prediction = float(np.clip(raw_unclipped, lower_clip, upper_clip))
            ar1_prediction = float(ar1_path.loc[quarter, "prediction"])
            prediction = float(
                ar1_prediction + float(ar1_blend_weight) * (raw_prediction - ar1_prediction)
            )
            # This decomposition follows the exact forecast algebra. It is a
            # predictive attribution, not a causal or national-accounts split.
            # Keeping clipping as an explicit component makes the pieces add
            # back to the published point estimate without hiding safeguards.
            attributions = {
                "attr_ar1_baseline": (1.0 - float(ar1_blend_weight)) * ar1_prediction,
                "attr_ridge_intercept": float(ar1_blend_weight) * float(coefficients[0]),
                "attr_clip_adjustment": float(ar1_blend_weight)
                * (raw_prediction - raw_unclipped),
            }
            for name, coefficient, value in zip(
                predictor_names, coefficients[1:], vector
            ):
                attributions[attribution_columns[name]] = (
                    float(ar1_blend_weight) * float(coefficient) * float(value)
                )
            for column in attribution_columns.values():
                attributions.setdefault(column, 0.0)
            if not np.isclose(sum(attributions.values()), prediction, atol=1e-10):
                raise RuntimeError(f"{region} {quarter.date()}: attribution does not reconcile")
            emitted[quarter] = {"prediction": prediction, **attributions}
        available_types = sorted(region_panel["indicator"].unique())
        for quarter in requested:
            if quarter <= last_target_quarter:
                prediction = target.get(quarter, np.nan)
                if not np.isfinite(prediction):
                    continue
            else:
                prediction = emitted[quarter]["prediction"]
            row = {
                "target_quarter": quarter,
                "region": region,
                "prediction": float(prediction),
                "lower_80": float(prediction) - width80,
                "upper_80": float(prediction) + width80,
                "lower_95": float(prediction) - width95,
                "upper_95": float(prediction) + width95,
                "model_id": model_id,
                "target_last_quarter": last_target_quarter,
                "target_horizon_quarters": max(
                    0, (quarter.year - last_target_quarter.year) * 4
                    + quarter.quarter - last_target_quarter.quarter
                ),
                "indicator_last_month": region_panel["reference_month"].max(),
                "indicator_release_date": region_panel["release_date"].max(),
                "indicator_types": ",".join(available_types),
                "indicator_members": int(region_panel["member"].nunique()),
                "ridge_penalty": float(ridge_penalty),
                "ar1_blend_weight": float(ar1_blend_weight),
                "vintage_quality": "release_lag_reconstruction",
            }
            if quarter in emitted:
                row.update({key: float(value) for key, value in emitted[quarter].items()
                            if key.startswith("attr_")})
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["target_quarter", "region"]).reset_index(drop=True)


def regional_multi_indicator_backtest(
    targets: pd.DataFrame,
    indicators: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    model_id: str,
    feature_types: list,
    evaluation_start: str | pd.Timestamp = "2021-01-01",
    target_lag_quarters: int = 2,
    origin_days_after_quarter_start: int = 44,
    ridge_penalty: float = 20.0,
    ar1_blend_weight: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score one shrunk multi-indicator specification at matched origins."""
    validate_regional_targets(targets)
    target_frame = targets.copy()
    target_frame["target_quarter"] = pd.to_datetime(target_frame["target_quarter"])
    weight_frame = weights.copy()
    weight_frame["target_quarter"] = pd.to_datetime(weight_frame["target_quarter"])
    complete = target_frame.groupby("target_quarter")["region"].agg(
        lambda values: set(values) == REQUIRED_REGIONS
    )
    evaluation_quarters = complete[
        complete & (complete.index >= pd.Timestamp(evaluation_start))
    ].index.sort_values()
    rows = []
    for quarter in evaluation_quarters:
        cutoff = quarter - pd.DateOffset(months=3 * int(target_lag_quarters))
        information_date = quarter + pd.Timedelta(days=int(origin_days_after_quarter_start))
        training = target_frame[target_frame["target_quarter"] <= cutoff]
        ar1 = regional_ar1_forecasts(training, [quarter])
        candidate = regional_multi_indicator_forecasts(
            training,
            indicators,
            [quarter],
            information_date,
            model_id=model_id,
            feature_types=feature_types,
            ridge_penalty=ridge_penalty,
            ar1_blend_weight=ar1_blend_weight,
        )
        actual = target_frame[target_frame["target_quarter"] == quarter][
            ["region", "gdp_growth_saar"]
        ].rename(columns={"gdp_growth_saar": "actual"})
        attribution_columns = [
            column for column in candidate.columns if column.startswith("attr_")
        ]
        comparison = actual.merge(
            ar1[["region", "prediction"]].rename(columns={"prediction": "prediction_ar1"}),
            on="region", validate="one_to_one",
        ).merge(
            candidate[["region", "prediction", "indicator_types", "indicator_last_month",
                       "indicator_release_date", *attribution_columns]].rename(
                columns={"prediction": "prediction_candidate"}
            ),
            on="region", validate="one_to_one",
        )
        comparison["target_quarter"] = quarter
        comparison["information_date"] = information_date
        comparison["target_data_cutoff"] = cutoff
        comparison["error_ar1"] = comparison["actual"] - comparison["prediction_ar1"]
        comparison["error_candidate"] = comparison["actual"] - comparison["prediction_candidate"]
        comparison["absolute_error_ar1"] = comparison["error_ar1"].abs()
        comparison["absolute_error_candidate"] = comparison["error_candidate"].abs()
        comparison["squared_error_ar1"] = comparison["error_ar1"] ** 2
        comparison["squared_error_candidate"] = comparison["error_candidate"] ** 2
        comparison["candidate_minus_ar1"] = comparison["prediction_candidate"] - comparison["prediction_ar1"]
        comparison["candidate_model_id"] = model_id
        comparison["backtest_id"] = MULTI_INDICATOR_BACKTEST_ID
        rows.append(comparison)
    regional = pd.concat(rows, ignore_index=True).sort_values(
        ["target_quarter", "region"]
    ).reset_index(drop=True)
    merged = regional.merge(
        weight_frame[["target_quarter", "region", "ppp_weight", "ppp_weight_version"]],
        on=["target_quarter", "region"], how="left", validate="one_to_one",
    )
    aggregate_rows = []
    for quarter, group in merged.groupby("target_quarter", sort=True):
        if set(group["region"]) != REQUIRED_REGIONS or not np.isclose(group["ppp_weight"].sum(), 1):
            raise ValueError(f"{quarter.date()}: invalid multi-indicator PPP aggregation")
        actual = float((group["actual"] * group["ppp_weight"]).sum())
        ar1 = float((group["prediction_ar1"] * group["ppp_weight"]).sum())
        candidate = float((group["prediction_candidate"] * group["ppp_weight"]).sum())
        aggregate_rows.append({
            "target_quarter": quarter,
            "information_date": group["information_date"].iloc[0],
            "target_data_cutoff": group["target_data_cutoff"].iloc[0],
            "actual": actual,
            "prediction_ar1": ar1,
            "prediction_candidate": candidate,
            "error_ar1": actual - ar1,
            "error_candidate": actual - candidate,
            "absolute_error_ar1": abs(actual - ar1),
            "absolute_error_candidate": abs(actual - candidate),
            "squared_error_ar1": (actual - ar1) ** 2,
            "squared_error_candidate": (actual - candidate) ** 2,
            "candidate_minus_ar1": candidate - ar1,
            "candidate_model_id": model_id,
            "ppp_weight_version": group["ppp_weight_version"].iloc[0],
            "backtest_id": MULTI_INDICATOR_BACKTEST_ID,
        })
    return regional, pd.DataFrame(aggregate_rows)


def summarize_multi_indicator_candidates(
    regional: pd.DataFrame,
    aggregate: pd.DataFrame,
) -> dict:
    """Evaluate nested candidates with the existing conservative promotion gate."""
    summaries = []
    for model_id in sorted(aggregate["candidate_model_id"].unique()):
        region_model = regional[regional["candidate_model_id"] == model_id].rename(columns={
            "prediction_candidate": "prediction_cli_bridge",
            "error_candidate": "error_cli_bridge",
            "absolute_error_candidate": "absolute_error_cli_bridge",
            "squared_error_candidate": "squared_error_cli_bridge",
        })
        aggregate_model = aggregate[aggregate["candidate_model_id"] == model_id].rename(columns={
            "prediction_candidate": "prediction_cli_bridge",
            "error_candidate": "error_cli_bridge",
            "absolute_error_candidate": "absolute_error_cli_bridge",
            "squared_error_candidate": "squared_error_cli_bridge",
        })
        summary = summarize_regional_backtest(region_model, aggregate_model)
        summary["backtest_id"] = MULTI_INDICATOR_BACKTEST_ID
        summary["candidate_model_id"] = model_id
        for comparison in summary["comparisons"]:
            comparison["candidate_mae"] = comparison.pop("cli_bridge_mae")
            comparison["candidate_rmse"] = comparison.pop("cli_bridge_rmse")
            comparison["candidate_bias"] = comparison.pop("cli_bridge_bias")
            comparison["candidate_mae_win"] = comparison.pop("cli_bridge_mae_win")
        loss_gate = summary["promotion_gate"]["criteria"][
            "aggregate_loss_improvement_95pct_confidence"
        ]
        loss_gate["actual_mean_candidate_minus_ar1"] = loss_gate.pop(
            "actual_mean_cli_minus_ar1"
        )
        summary["promotion_gate"]["decision"] = (
            f"promote {model_id}"
            if summary["promotion_gate"]["passed"]
            else "retain regional AR(1) PPP benchmark"
        )
        summaries.append(summary)
    selected = min(
        summaries,
        key=lambda item: next(
            row["candidate_mae"] for row in item["comparisons"] if row["scope"] == "ppp_aggregate"
        ),
    )
    return {
        "schema_version": "1.0",
        "backtest_id": MULTI_INDICATOR_BACKTEST_ID,
        "selection_rule": "lowest PPP-aggregate MAE among pre-specified nested candidates",
        "selection_caveat": "Development selection uses the same latest-vintage evaluation window; prospective confirmation remains required.",
        "selected_model_id": selected["candidate_model_id"],
        "selected_promotion_gate": selected["promotion_gate"],
        "candidate_summaries": summaries,
    }


def regional_matched_origin_backtest(
    targets: pd.DataFrame,
    indicators: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    evaluation_start: str | pd.Timestamp = "2021-01-01",
    target_lag_quarters: int = 2,
    origin_days_after_quarter_start: int = 44,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare CLI and AR(1) regional forecasts at identical pseudo-real-time origins.

    Each origin is 44 days after the target quarter starts, when the final CLI
    month of the preceding quarter is available under the 45-day reconstructed
    release lag. Regional GDP training data are conservatively truncated two
    quarters before the target. The scoring target remains latest-revised GDP,
    so this is a matched-origin sensitivity test rather than first-release
    evidence.
    """
    validate_regional_targets(targets)
    required_weights = {"target_quarter", "region", "ppp_weight"}
    if not required_weights.issubset(weights):
        raise ValueError(f"regional backtest weights missing {sorted(required_weights - set(weights))}")
    target_frame = targets.copy()
    target_frame["target_quarter"] = pd.to_datetime(target_frame["target_quarter"])
    weight_frame = weights.copy()
    weight_frame["target_quarter"] = pd.to_datetime(weight_frame["target_quarter"])
    complete = target_frame.groupby("target_quarter")["region"].agg(
        lambda values: set(values) == REQUIRED_REGIONS
    )
    evaluation_quarters = complete[
        complete & (complete.index >= pd.Timestamp(evaluation_start))
    ].index.sort_values()
    if evaluation_quarters.empty:
        raise ValueError("regional matched-origin backtest has no complete evaluation quarters")

    rows = []
    for quarter in evaluation_quarters:
        target_cutoff = quarter - pd.DateOffset(months=3 * int(target_lag_quarters))
        information_date = quarter + pd.Timedelta(days=int(origin_days_after_quarter_start))
        training_targets = target_frame[target_frame["target_quarter"] <= target_cutoff]
        validate_regional_targets(training_targets)
        ar1 = regional_ar1_forecasts(training_targets, [quarter])
        cli = regional_cli_bridge_forecasts(
            training_targets, indicators, [quarter], information_date
        )
        actual = target_frame[target_frame["target_quarter"] == quarter][
            ["region", "gdp_growth_saar"]
        ].rename(columns={"gdp_growth_saar": "actual"})
        comparison = actual.merge(
            ar1[["region", "prediction"]].rename(columns={"prediction": "prediction_ar1"}),
            on="region",
            validate="one_to_one",
        ).merge(
            cli[["region", "prediction", "indicator_last_month", "indicator_release_date"]].rename(
                columns={"prediction": "prediction_cli_bridge"}
            ),
            on="region",
            validate="one_to_one",
        )
        if set(comparison["region"]) != REQUIRED_REGIONS:
            raise ValueError(f"{quarter.date()}: incomplete regional backtest comparison")
        comparison["target_quarter"] = quarter
        comparison["information_date"] = information_date
        comparison["target_data_cutoff"] = target_cutoff
        comparison["error_ar1"] = comparison["actual"] - comparison["prediction_ar1"]
        comparison["error_cli_bridge"] = comparison["actual"] - comparison["prediction_cli_bridge"]
        comparison["absolute_error_ar1"] = comparison["error_ar1"].abs()
        comparison["absolute_error_cli_bridge"] = comparison["error_cli_bridge"].abs()
        comparison["squared_error_ar1"] = comparison["error_ar1"] ** 2
        comparison["squared_error_cli_bridge"] = comparison["error_cli_bridge"] ** 2
        comparison["candidate_minus_ar1"] = (
            comparison["prediction_cli_bridge"] - comparison["prediction_ar1"]
        )
        comparison["backtest_id"] = REGIONAL_BACKTEST_ID
        comparison["target_vintage_quality"] = "latest_vintage"
        rows.append(comparison)
    regional = pd.concat(rows, ignore_index=True).sort_values(
        ["target_quarter", "region"]
    ).reset_index(drop=True)

    merged = regional.merge(
        weight_frame[["target_quarter", "region", "ppp_weight", "ppp_weight_version"]],
        on=["target_quarter", "region"],
        how="left",
        validate="one_to_one",
    )
    if merged["ppp_weight"].isna().any():
        raise ValueError("regional matched-origin backtest has missing PPP weights")
    aggregate_rows = []
    for quarter, group in merged.groupby("target_quarter", sort=True):
        if set(group["region"]) != REQUIRED_REGIONS or not np.isclose(
            group["ppp_weight"].sum(), 1.0, atol=1e-6
        ):
            raise ValueError(f"{quarter.date()}: invalid PPP aggregation in regional backtest")
        actual = float((group["actual"] * group["ppp_weight"]).sum())
        ar1_prediction = float((group["prediction_ar1"] * group["ppp_weight"]).sum())
        cli_prediction = float((group["prediction_cli_bridge"] * group["ppp_weight"]).sum())
        aggregate_rows.append({
            "target_quarter": quarter,
            "information_date": group["information_date"].iloc[0],
            "target_data_cutoff": group["target_data_cutoff"].iloc[0],
            "actual": actual,
            "prediction_ar1": ar1_prediction,
            "prediction_cli_bridge": cli_prediction,
            "error_ar1": actual - ar1_prediction,
            "error_cli_bridge": actual - cli_prediction,
            "absolute_error_ar1": abs(actual - ar1_prediction),
            "absolute_error_cli_bridge": abs(actual - cli_prediction),
            "squared_error_ar1": (actual - ar1_prediction) ** 2,
            "squared_error_cli_bridge": (actual - cli_prediction) ** 2,
            "candidate_minus_ar1": cli_prediction - ar1_prediction,
            "ppp_weight_version": group["ppp_weight_version"].iloc[0],
            "backtest_id": REGIONAL_BACKTEST_ID,
            "target_vintage_quality": "latest_vintage",
        })
    aggregate = pd.DataFrame(aggregate_rows)
    return regional, aggregate


def summarize_regional_backtest(
    regional: pd.DataFrame,
    aggregate: pd.DataFrame,
    *,
    minimum_quarters: int = 20,
    bootstrap_repetitions: int = 5000,
    block_length: int = 4,
    random_seed: int = 20260821,
) -> dict:
    """Score the matched-origin challenger and evaluate a conservative promotion gate."""
    required = {
        "actual", "prediction_ar1", "prediction_cli_bridge",
        "absolute_error_ar1", "absolute_error_cli_bridge",
        "squared_error_ar1", "squared_error_cli_bridge",
    }
    if not required.issubset(regional) or not required.issubset(aggregate):
        raise ValueError("regional backtest summary inputs are incomplete")

    def metrics(frame: pd.DataFrame, scope: str) -> dict:
        ar1_mae = float(frame["absolute_error_ar1"].mean())
        cli_mae = float(frame["absolute_error_cli_bridge"].mean())
        return {
            "scope": scope,
            "observations": int(len(frame)),
            "ar1_mae": ar1_mae,
            "cli_bridge_mae": cli_mae,
            "ar1_rmse": float(np.sqrt(frame["squared_error_ar1"].mean())),
            "cli_bridge_rmse": float(np.sqrt(frame["squared_error_cli_bridge"].mean())),
            "ar1_bias": float((frame["prediction_ar1"] - frame["actual"]).mean()),
            "cli_bridge_bias": float((frame["prediction_cli_bridge"] - frame["actual"]).mean()),
            "relative_mae_improvement_percent": (
                float(100 * (ar1_mae - cli_mae) / ar1_mae) if ar1_mae else None
            ),
            "cli_bridge_mae_win": bool(cli_mae < ar1_mae),
        }

    comparisons = [metrics(group, region) for region, group in regional.groupby("region", sort=True)]
    aggregate_metrics = metrics(aggregate, "ppp_aggregate")
    comparisons.append(aggregate_metrics)
    loss_difference = (
        aggregate["absolute_error_cli_bridge"] - aggregate["absolute_error_ar1"]
    ).to_numpy(dtype=float)
    rng = np.random.default_rng(int(random_seed))
    draws = []
    blocks = int(np.ceil(len(loss_difference) / int(block_length)))
    offsets = np.arange(int(block_length))
    for _ in range(int(bootstrap_repetitions)):
        starts = rng.integers(0, len(loss_difference), size=blocks)
        indices = np.concatenate([(start + offsets) % len(loss_difference) for start in starts])[
            :len(loss_difference)
        ]
        draws.append(float(loss_difference[indices].mean()))
    confidence_interval = np.quantile(draws, [0.025, 0.975])
    regional_only = comparisons[:-1]
    region_wins = sum(item["cli_bridge_mae_win"] for item in regional_only)
    degradations = [
        -item["relative_mae_improvement_percent"]
        for item in regional_only
        if item["relative_mae_improvement_percent"] is not None
        and item["relative_mae_improvement_percent"] < 0
    ]
    criteria = {
        "minimum_evaluation_quarters": {
            "threshold": int(minimum_quarters),
            "actual": int(len(aggregate)),
            "passed": bool(len(aggregate) >= int(minimum_quarters)),
        },
        "positive_aggregate_mae_improvement": {
            "threshold_percent": 0.0,
            "actual_percent": aggregate_metrics["relative_mae_improvement_percent"],
            "passed": bool(aggregate_metrics["relative_mae_improvement_percent"] > 0),
        },
        "aggregate_loss_improvement_95pct_confidence": {
            "threshold": "upper bound below zero",
            "actual_mean_cli_minus_ar1": float(loss_difference.mean()),
            "confidence_interval_95": [float(confidence_interval[0]), float(confidence_interval[1])],
            "passed": bool(confidence_interval[1] < 0),
        },
        "regional_mae_wins": {
            "threshold": 4,
            "actual": int(region_wins),
            "passed": bool(region_wins >= 4),
        },
        "maximum_regional_mae_degradation": {
            "threshold_percent": 25.0,
            "actual_percent": float(max(degradations, default=0.0)),
            "passed": bool(max(degradations, default=0.0) <= 25.0),
        },
    }
    passed = all(item["passed"] for item in criteria.values())
    return {
        "schema_version": "1.0",
        "backtest_id": REGIONAL_BACKTEST_ID,
        "evaluation_start": pd.to_datetime(aggregate["target_quarter"]).min().date().isoformat(),
        "evaluation_end": pd.to_datetime(aggregate["target_quarter"]).max().date().isoformat(),
        "evaluation_quarters": int(len(aggregate)),
        "origin_rule": "target quarter start plus 44 days",
        "target_availability_rule": "regional GDP through target quarter minus two quarters",
        "indicator_availability_rule": "release_date no later than information_date",
        "target_vintage_quality": "latest_vintage_sensitivity",
        "bootstrap": {
            "method": "circular moving-block bootstrap of aggregate absolute-loss differences",
            "repetitions": int(bootstrap_repetitions),
            "block_length_quarters": int(block_length),
            "random_seed": int(random_seed),
        },
        "comparisons": comparisons,
        "promotion_gate": {
            "passed": bool(passed),
            "criteria": criteria,
            "decision": (
                "promote regional CLI bridge" if passed
                else "retain regional AR(1) PPP benchmark"
            ),
        },
    }


def aggregate_regional_nowcasts(
    forecasts: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    model_id: str = MODEL_ID,
) -> pd.DataFrame:
    """Aggregate matched regional predictions using time-varying PPP weights.

    Both inputs require ``target_quarter`` and ``region``. Forecasts require
    ``prediction``; weights require ``ppp_weight``. Missing regions or weights
    that do not sum to one fail closed instead of silently changing coverage.
    """
    required_forecast = {"target_quarter", "region", "prediction"}
    required_weights = {"target_quarter", "region", "ppp_weight"}
    if not required_forecast.issubset(forecasts):
        raise ValueError(f"regional forecasts missing {sorted(required_forecast - set(forecasts))}")
    if not required_weights.issubset(weights):
        raise ValueError(f"PPP weights missing {sorted(required_weights - set(weights))}")
    merged = forecasts.merge(weights, on=["target_quarter", "region"], how="inner", validate="one_to_one")
    rows = []
    for quarter, group in merged.groupby("target_quarter", sort=True):
        regions = set(group["region"])
        if regions != REQUIRED_REGIONS:
            raise ValueError(f"{quarter}: regional coverage mismatch: {sorted(regions ^ REQUIRED_REGIONS)}")
        total = float(group["ppp_weight"].sum())
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"{quarter}: PPP weights sum to {total}, not one")
        row = {
            "target_quarter": quarter,
            "model_id": model_id,
            "prediction": float(np.sum(group["prediction"] * group["ppp_weight"])),
            "ppp_weight_version": group.get("ppp_weight_version", pd.Series(["unknown"])).iloc[0],
        }
        for bound in ("lower_80", "upper_80", "lower_95", "upper_95"):
            if bound in group and group[bound].notna().all():
                row[bound] = float(np.sum(group[bound] * group["ppp_weight"]))
        rows.append(row)
    return pd.DataFrame(rows)


def architecture_disagreement(top_down: pd.DataFrame, bottom_up: pd.DataFrame) -> pd.DataFrame:
    """Report top-down/bottom-up disagreement as model uncertainty."""
    merged = top_down[["target_quarter", "prediction"]].merge(
        bottom_up[["target_quarter", "prediction"]],
        on="target_quarter",
        suffixes=("_top_down", "_bottom_up"),
        validate="one_to_one",
    )
    merged["architecture_disagreement"] = (
        merged["prediction_top_down"] - merged["prediction_bottom_up"]
    ).abs()
    return merged
