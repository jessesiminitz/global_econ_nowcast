"""Fit and export the genuine ragged-edge mixed-frequency DFM candidate."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from data_contracts import estimate_type_for, horizon_months
from model_lib import fit_dynamic_factor_mq
from paths import CSV, JSON


def _json_value(value):
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def main() -> None:
    panel = pd.read_csv(CSV / "panel_monthly.csv", index_col=0, parse_dates=True)
    gdp = pd.read_csv(CSV / "gdp_quarterly.csv", index_col=0, parse_dates=True).iloc[:, 0]
    cols = list(panel.columns)
    fitted = fit_dynamic_factor_mq(panel, gdp, cols, n_factors=1, idiosyncratic_ar1=True)
    result, params = fitted["result"], fitted["params"]

    with (JSON / "run_config.json").open() as handle:
        run_config = json.load(handle)
    information_date = pd.Timestamp(run_config["information_date"])
    last_actual_q = pd.Timestamp(gdp.index.max())
    targets = pd.date_range(last_actual_q + pd.DateOffset(months=3), periods=4, freq="QS")
    last_month = panel.index.max().to_period("M")
    final_target_month = (targets[-1] + pd.offsets.QuarterEnd(startingMonth=3)).to_period("M")
    steps = max(1, final_target_month.ordinal - last_month.ordinal)
    future = result.get_forecast(steps=steps)
    future_mean = future.predicted_mean
    future80, future95 = future.conf_int(alpha=0.20), future.conf_int(alpha=0.05)
    gdp_mean = float(result.model._endog_mean["gdp_growth_saar"])
    gdp_std = float(result.model._endog_std["gdp_growth_saar"])

    rows = []
    for target_q in targets:
        q_month = (target_q + pd.offsets.QuarterEnd(startingMonth=3)).to_period("M")
        if q_month <= last_month:
            # In-sample missing quarterly observations are returned on the
            # standardized model scale; restore the published GDP-growth scale.
            standardized = float(result.fittedvalues.loc[q_month, "gdp_growth_saar"])
            prediction = gdp_mean + gdp_std * standardized
            pred = result.get_prediction(start=q_month, end=q_month)
            ci80, ci95 = pred.conf_int(alpha=0.20), pred.conf_int(alpha=0.05)
            lower80 = gdp_mean + gdp_std * float(ci80.iloc[0]["lower gdp_growth_saar"])
            upper80 = gdp_mean + gdp_std * float(ci80.iloc[0]["upper gdp_growth_saar"])
            lower95 = gdp_mean + gdp_std * float(ci95.iloc[0]["lower gdp_growth_saar"])
            upper95 = gdp_mean + gdp_std * float(ci95.iloc[0]["upper gdp_growth_saar"])
        else:
            prediction = float(future_mean.loc[q_month, "gdp_growth_saar"])
            lower80 = float(future80.loc[q_month, "lower gdp_growth_saar"])
            upper80 = float(future80.loc[q_month, "upper gdp_growth_saar"])
            lower95 = float(future95.loc[q_month, "lower gdp_growth_saar"])
            upper95 = float(future95.loc[q_month, "upper gdp_growth_saar"])
        rows.append({
            "target_quarter": target_q.date().isoformat(),
            "information_date": information_date.date().isoformat(),
            "model_id": params["model_id"],
            "estimate_type": estimate_type_for(information_date, target_q),
            "horizon_months": horizon_months(information_date, target_q),
            "prediction": prediction,
            "lower_80": lower80, "upper_80": upper80,
            "lower_95": lower95, "upper_95": upper95,
            "vintage_quality": "latest_vintage",
            "publication_status": "development_only",
        })
    forecasts = pd.DataFrame(rows)
    forecasts.to_csv(CSV / "dynamic_factor_forecasts.csv", index=False)

    # Compute the effect of the newest month's releases while holding the
    # previous fit fixed, so this is data news rather than parameter refitting.
    previous_panel = panel.iloc[:-1]
    previous = fit_dynamic_factor_mq(previous_panel, gdp, cols, n_factors=1, idiosyncratic_ar1=True)["result"]
    updated_monthly = panel[cols].asfreq("MS")
    updated_monthly.index = updated_monthly.index.to_period("M")
    updated_quarterly = gdp[gdp.index >= panel.index.min()].to_frame("gdp_growth_saar")
    updated_quarterly.index = updated_quarterly.index.to_period("Q")
    impact_month = (targets[1] + pd.offsets.QuarterEnd(startingMonth=3)).to_period("M")
    news = previous.news(
        updated_monthly,
        comparison_type="updated",
        endog_quarterly=updated_quarterly,
        impact_date=str(impact_month),
        impacted_variable="gdp_growth_saar",
    )
    details = news.details_by_impact.reset_index().to_dict(orient="records")
    news_export = {
        "schema_version": "1.0",
        "model_id": params["model_id"],
        "information_date": information_date.date().isoformat(),
        "impact_target_month": str(impact_month),
        "label": "predictive release-news effects; not causal contributions",
        "updates": [{key: _json_value(value) for key, value in row.items()} for row in details],
    }
    with (JSON / "dynamic_factor_news.json").open("w") as handle:
        json.dump(news_export, handle, indent=2, sort_keys=True)
        handle.write("\n")

    status = {
        **params,
        "evidence_status": "development_only",
        "publication_eligible": False,
        "forecast_records": len(forecasts),
        "news_updates": len(details),
        "note": "State-space candidate fitted; matched-origin and prospective promotion remain gated.",
    }
    with (JSON / "dynamic_factor_status.json").open("w") as handle:
        json.dump(status, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
