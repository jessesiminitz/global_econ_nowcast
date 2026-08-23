"""Build a release-lag-reconstructed regional policy-rate signal panel."""
from __future__ import annotations

import io
import json
import os

import pandas as pd
import requests

from paths import CSV, JSON


CATALOG_PATH = JSON / "regional_financial_conditions_catalog.json"
OUTPUT_PATH = CSV / "regional_financial_panel.csv"
STATUS_PATH = JSON / "regional_financial_panel_status.json"
BIS_URL = "https://stats.bis.org/api/v1/data/{series_id}"
UA = {"User-Agent": "global-econ-nowcast/2.0 regional financial research pipeline"}
RELEASE_LAG_DAYS = 45


def _fetch_bis(series_id: str) -> pd.DataFrame:
    response = requests.get(
        BIS_URL.format(series_id=series_id),
        params={"format": "csv"},
        headers={**UA, "Accept": "text/csv"},
        timeout=90,
    )
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    required = {"FREQ", "REF_AREA", "TIME_PERIOD", "OBS_VALUE"}
    if not required.issubset(frame):
        raise RuntimeError(f"unexpected BIS response for {series_id}")
    expected_member = series_id.rsplit(".", 1)[-1]
    frame = frame[(frame["FREQ"] == "M") & (frame["REF_AREA"] == expected_member)].copy()
    if frame.empty:
        raise RuntimeError(f"BIS returned no monthly observations for {series_id}")
    frame["reference_month"] = pd.PeriodIndex(frame["TIME_PERIOD"], freq="M").to_timestamp()
    frame["policy_rate"] = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    frame = frame.dropna(subset=["policy_rate"]).sort_values("reference_month")
    if frame["reference_month"].duplicated().any():
        raise RuntimeError(f"BIS policy-rate series is not unique by month: {series_id}")
    return frame[["reference_month", "policy_rate"]]


def main() -> None:
    catalog = json.loads(CATALOG_PATH.read_text())
    run_config = json.loads((JSON / "run_config.json").read_text())
    information_date = pd.Timestamp(
        os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"])
    ).normalize()
    member_region = {
        member: region
        for region, members in catalog["candidate_block"]["coverage"].items()
        for member in members
    }
    rows = []
    coverage = {}
    for item in catalog["verified_series"]:
        member = item["member"]
        series_id = item["series_id"]
        frame = _fetch_bis(series_id)
        frame = frame[
            (frame["reference_month"] >= pd.Timestamp("2000-01-01"))
            & (frame["reference_month"] <= information_date)
        ].copy()
        # A three-month change is comparable across economies without using
        # full-sample standardization. Sign reversal makes easing positive.
        frame["value"] = -frame["policy_rate"].diff(3)
        frame["release_date"] = (
            frame["reference_month"] + pd.offsets.MonthEnd(0)
            + pd.Timedelta(days=RELEASE_LAG_DAYS)
        )
        frame = frame.dropna(subset=["value"])
        for row in frame.itertuples(index=False):
            rows.append({
                "reference_month": row.reference_month,
                "release_date": row.release_date,
                "region": member_region[member],
                "member": member,
                "indicator": "financial_conditions",
                "value": float(row.value),
                "source": "bis",
                "series_id": series_id,
                "frequency": "M",
                "seasonal_adjustment": "NSA",
                "transform": "sign_flipped_3m_policy_rate_change",
                "vintage_quality": "release_lag_reconstruction",
            })
        eligible = frame[frame["release_date"] <= information_date]
        coverage[member] = {
            "region": member_region[member],
            "series_id": series_id,
            "observations": int(len(frame)),
            "first_reference_month": frame["reference_month"].min().date().isoformat(),
            "last_reference_month": frame["reference_month"].max().date().isoformat(),
            "last_release_gated_reference_month": (
                eligible["reference_month"].max().date().isoformat() if len(eligible) else None
            ),
        }
    panel = pd.DataFrame(rows).sort_values(
        ["reference_month", "region", "member"]
    ).reset_index(drop=True)
    if set(panel["region"]) != set(catalog["candidate_block"]["coverage"]):
        raise RuntimeError("financial panel does not cover all seven modeled geographies")
    panel.to_csv(OUTPUT_PATH, index=False)
    status = {
        "schema_version": "1.0",
        "information_date": information_date.date().isoformat(),
        "row_count": int(len(panel)),
        "regions": sorted(panel["region"].unique().tolist()),
        "members": sorted(panel["member"].unique().tolist()),
        "member_count": int(panel["member"].nunique()),
        "source": "BIS WS_CBPOL",
        "transform": "sign_flipped_3m_policy_rate_change",
        "release_lag_days": RELEASE_LAG_DAYS,
        "vintage_quality": "release_lag_reconstruction",
        "selection_use": "development_challenger_only",
        "coverage": coverage,
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
