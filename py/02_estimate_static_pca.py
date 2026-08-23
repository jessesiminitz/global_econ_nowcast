"""Fit the static PCA bridge benchmark and write governed decompositions."""
from __future__ import annotations

import json
import os

import pandas as pd

from model_lib import fit_static_pca_bridge, forecast_quarters
from paths import CSV, JSON, TXT

FORECAST_QUARTERS = 4
MODEL_ID = "static_pca_bridge_v1"


def main() -> None:
    panel = pd.read_csv(CSV / "panel_monthly.csv", index_col=0, parse_dates=True)
    gdp = pd.read_csv(CSV / "gdp_quarterly.csv", index_col=0, parse_dates=True).iloc[:, 0]
    cols = list(panel.columns)
    with (JSON / "run_config.json").open() as handle:
        run_config = json.load(handle)
    information_date = pd.Timestamp(os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"]))
    result = fit_static_pca_bridge(panel, gdp, cols)
    contrib, params = result["contrib"].copy(), result["params"]
    contrib["estimate_type"] = "backcast"
    contrib["is_forecast"] = False
    contrib["model_id"] = MODEL_ID
    contrib["information_date"] = information_date.date().isoformat()
    forecast = forecast_quarters(panel, gdp, cols, params=params, n_ahead=FORECAST_QUARTERS, information_date=information_date)
    output = pd.concat([contrib, forecast], sort=False)
    output.to_csv(CSV / "quarterly_decomposition_static_pca.csv")
    output.to_csv(CSV / "quarterly_decomposition.csv")
    with (JSON / "model_params_static_pca.json").open("w") as handle:
        json.dump(params, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (TXT / "model_params.txt").open("w") as handle:
        handle.write(f"model_id={MODEL_ID}\n")
        handle.write(f"n_factors={params['n_factors']}\n")
        handle.write(f"ridge_alpha={params['ridge_alpha']}\n")
        handle.write(f"r2_sse_sst={params['r2']}\n")
    print(f"{MODEL_ID}: {params['n_factors']} factors, SSE/SST R2={params['r2']:.3f}")
    print(output.tail(6).round(3))


if __name__ == "__main__":
    main()
