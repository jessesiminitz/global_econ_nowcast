"""Build a contemporaneously observable regional credit/market-stress panel."""
from __future__ import annotations

import json
import os

import pandas as pd
import requests

from paths import CSV, JSON


OUTPUT_PATH = CSV / "regional_credit_market_panel.csv"
STATUS_PATH = JSON / "regional_credit_market_panel_status.json"
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
VIX_SERIES = "VIXCLS"
CREDIT_SERIES = {
    region: "BAA10YM" for region in [
        "united_states", "euro_area", "china", "india", "japan",
        "other_advanced", "other_emerging",
    ]
}


def _fetch_fred(series_id: str, information_date: pd.Timestamp) -> pd.Series:
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY is required")
    response = requests.get(
        FRED_URL,
        params={
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": "1995-01-01",
            "observation_end": information_date.date().isoformat(),
        },
        timeout=90,
    )
    response.raise_for_status()
    observations = response.json()["observations"]
    values = pd.Series(
        [item["value"] for item in observations],
        index=pd.to_datetime([item["date"] for item in observations]),
        name=series_id,
    )
    return pd.to_numeric(values, errors="coerce").dropna().sort_index()


def _monthly_condition(series: pd.Series) -> pd.Series:
    monthly = series.resample("MS").mean()
    easing = -monthly.diff(3)
    trailing_mean = easing.rolling(60, min_periods=24).mean()
    trailing_scale = easing.rolling(60, min_periods=24).std(ddof=0).clip(lower=0.1)
    return ((easing - trailing_mean) / trailing_scale).dropna()


def main() -> None:
    run_config = json.loads((JSON / "run_config.json").read_text())
    information_date = pd.Timestamp(
        os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"])
    ).normalize()
    raw = {
        series_id: _fetch_fred(series_id, information_date)
        for series_id in sorted(set(CREDIT_SERIES.values()) | {VIX_SERIES})
    }
    transformed = {series_id: _monthly_condition(series) for series_id, series in raw.items()}
    rows = []
    coverage = {}
    for region, credit_id in CREDIT_SERIES.items():
        combined = pd.concat(
            {
                "credit_spread": transformed[credit_id],
                "market_volatility": transformed[VIX_SERIES],
            },
            axis=1,
        ).dropna()
        combined["value"] = combined.mean(axis=1)
        for reference_month, item in combined.iterrows():
            rows.append({
                "reference_month": reference_month,
                "release_date": reference_month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1),
                "region": region,
                "member": region,
                "indicator": "financial_conditions",
                "value": float(item["value"]),
                "source": "fred",
                "series_id": f"{credit_id}+{VIX_SERIES}",
                "frequency": "M",
                "seasonal_adjustment": "NSA",
                "transform": "mean_of_trailing_60m_zscores_of_sign_flipped_3m_changes",
                "vintage_quality": "provider_observation_date_latest_vintage",
            })
        eligible = combined.index[
            combined.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
            <= information_date
        ]
        coverage[region] = {
            "credit_series_id": credit_id,
            "market_stress_series_id": VIX_SERIES,
            "observations": int(len(combined)),
            "first_reference_month": combined.index.min().date().isoformat(),
            "last_reference_month": combined.index.max().date().isoformat(),
            "last_release_gated_reference_month": eligible.max().date().isoformat(),
        }
    panel = pd.DataFrame(rows).sort_values(["reference_month", "region"])
    if set(panel["region"]) != set(CREDIT_SERIES):
        raise RuntimeError("credit/market panel does not cover all seven geographies")
    panel.to_csv(OUTPUT_PATH, index=False)
    status = {
        "schema_version": "1.0",
        "information_date": information_date.date().isoformat(),
        "row_count": int(len(panel)),
        "regions": sorted(panel["region"].unique()),
        "source": "FRED/Moody's/CBOE",
        "dimensions": ["corporate_credit_spread", "market_volatility"],
        "release_rule": "daily market observations aggregated monthly; available next calendar day",
        "release_lag_days": 1,
        "vintage_quality": "provider_observation_date_latest_vintage",
        "selection_use": "development_challenger_only",
        "coverage": coverage,
        "geographic_caveat": (
            "Moody's US Baa spread and the VIX are common global-market proxies repeated "
            "across regions; they are not locally measured financial conditions."
        ),
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
