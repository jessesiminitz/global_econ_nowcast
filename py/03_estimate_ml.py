"""Fit the fold-safe raw-indicator elastic-net research candidate."""
from __future__ import annotations

import json
import os

import pandas as pd

from model_lib import fit_elastic_net, forecast_quarters
from paths import CSV, JSON, TXT

FORECAST_QUARTERS = 4
MODEL_ID = "elastic_net_raw_v2"


def main() -> None:
    panel = pd.read_csv(CSV / "panel_monthly.csv", index_col=0, parse_dates=True)
    gdp = pd.read_csv(CSV / "gdp_quarterly.csv", index_col=0, parse_dates=True).iloc[:, 0]
    cols = list(panel.columns)
    with (JSON / "run_config.json").open() as handle:
        run_config = json.load(handle)
    information_date = pd.Timestamp(os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"]))
    result = fit_elastic_net(panel, gdp, cols)
    contrib, params = result["contrib"].copy(), result["params"]
    contrib["estimate_type"] = "backcast"
    contrib["is_forecast"] = False
    contrib["model_id"] = MODEL_ID
    contrib["information_date"] = information_date.date().isoformat()
    forecast = forecast_quarters(panel, gdp, cols, params=params, n_ahead=FORECAST_QUARTERS, information_date=information_date)
    output = pd.concat([contrib, forecast], sort=False)
    output.to_csv(CSV / "quarterly_decomposition_elastic_net.csv")
    output.to_csv(CSV / "quarterly_decomposition_ml.csv")
    serializable = {key: value for key, value in params.items() if key != "cv"}
    serializable["cv"] = {key: value for key, value in params["cv"].items() if key not in {"candidates", "fold_scaler_means"}}
    with (JSON / "model_params_elastic_net.json").open("w") as handle:
        json.dump(serializable, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (TXT / "model_params_ml.txt").open("w") as handle:
        handle.write(f"model_id={MODEL_ID}\n")
        handle.write(f"feature_representation={params['feature_representation']}\n")
        handle.write(f"alpha={params['alpha_enet']}\n")
        handle.write(f"l1_ratio={params['l1_ratio_enet']}\n")
        handle.write(f"r2_sse_sst={params['r2']}\n")
    print(f"{MODEL_ID}: alpha={params['alpha_enet']:.5f}, l1_ratio={params['l1_ratio_enet']:.2f}, SSE/SST R2={params['r2']:.3f}")
    print(output.tail(6).round(3))


if __name__ == "__main__":
    main()
