"""Build the hybrid as-of SQLite store from the current fetched snapshot.

The checked-in panel is not a historical-vintage dataset.  This importer is
therefore deliberately conservative: each value is exposed according to the
catalogued release lag and marked ``release_lag_reconstruction``.  A future
provider adapter can insert true archived vintages through the same
``Observation`` contract without changing model or evaluation code.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone

import pandas as pd

from data_contracts import AsOfStore, Observation, file_sha256, load_catalog, validate_target
from paths import CSV, DATA, JSON, ROOT


STORE_PATH = DATA / "asof.sqlite"
CATALOG_PATH = JSON / "series_catalog.json"
TARGET_ID = "gdp_growth_saar"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _release_date(reference: pd.Timestamp, frequency: str, lag_days: int) -> pd.Timestamp:
    reference = pd.Timestamp(reference).normalize()
    if frequency.upper() == "M":
        period_end = reference + pd.offsets.MonthEnd(0)
    elif frequency.upper() == "Q":
        period_end = reference + pd.offsets.QuarterEnd(startingMonth=3)
    else:
        raise ValueError(f"unsupported reconstruction frequency: {frequency}")
    return (period_end + pd.Timedelta(days=int(lag_days))).normalize()


def build_store() -> dict:
    catalog = load_catalog(CATALOG_PATH)
    with (JSON / "run_config.json").open() as handle:
        run_config = json.load(handle)
    information_date = os.environ.get("NOWCAST_INFORMATION_DATE", run_config["information_date"])
    panel_path = CSV / "panel_monthly.csv"
    target_path = CSV / "gdp_quarterly.csv"
    panel = pd.read_csv(panel_path, index_col=0, parse_dates=True).sort_index()
    target = pd.read_csv(target_path, index_col=0, parse_dates=True).iloc[:, 0].sort_index()

    target_spec = catalog["series"][TARGET_ID]
    validate_target(target, target_spec)
    qoq = ((1 + target / 100) ** 0.25 - 1) * 100
    level_proxy = (1 + qoq / 100).cumprod() * 100
    pd.DataFrame({
        "gdp_growth_qoq": qoq,
        "gdp_growth_saar": target,
        "gdp_growth_yoy": level_proxy.pct_change(4) * 100,
    }).to_csv(CSV / "gdp_growth_measures.csv")
    with (JSON / "target_metadata.json").open("w") as handle:
        json.dump({
            "source": target_spec["source"],
            "series_id": target_spec["series_id"],
            "frequency": target_spec["frequency"],
            "unit": target_spec["unit"],
            "seasonal_adjustment": target_spec["seasonal_adjustment"],
            "concept": target_spec["concept"],
            "construction": "compounded_from_quarterly_sa_level",
            "validated": True,
            "vintage_quality": "release_lag_reconstruction",
        }, handle, indent=2, sort_keys=True)
        handle.write("\n")

    observations = []
    for series_id in panel.columns:
        if series_id not in catalog["series"]:
            raise ValueError(f"panel series {series_id!r} is absent from the versioned catalog")
        spec = catalog["series"][series_id]
        for reference, value in panel[series_id].dropna().items():
            release = _release_date(reference, spec["frequency"], spec["release_lag_days"])
            observations.append(
                Observation(
                    series_id=series_id,
                    reference_period=reference.date().isoformat(),
                    release_date=release.date().isoformat(),
                    vintage_date=release.date().isoformat(),
                    value=float(value),
                    source=spec["source"],
                    frequency=spec["frequency"],
                    unit=spec["unit"],
                    seasonal_adjustment=spec["seasonal_adjustment"],
                    transform_version=spec["transform_version"],
                    status="observed",
                    vintage_quality="release_lag_reconstruction",
                )
            )

    target_rows = []
    for reference, value in target.items():
        release = _release_date(reference, "Q", target_spec["release_lag_days"])
        target_rows.append(
            {
                "series_id": TARGET_ID,
                "reference_period": reference,
                "release_date": release,
                "vintage_date": release,
                "release_type": "latest_revised",
                "value": float(value),
                "vintage_quality": "release_lag_reconstruction",
            }
        )

    with AsOfStore(STORE_PATH) as store:
        store.replace_observations(observations)
        store.replace_target_releases(target_rows)
        regional_vintage_path = CSV / "regional_gdp_first_release.csv"
        regional_vintage_rows = []
        if regional_vintage_path.exists():
            regional_vintages = pd.read_csv(
                regional_vintage_path,
                parse_dates=["target_quarter", "release_date", "vintage_date"],
            )
            regional_vintage_rows = [{
                "series_id": f"regional_gdp_growth_saar:{row.region}",
                "reference_period": row.target_quarter,
                "release_date": row.release_date,
                "vintage_date": row.vintage_date,
                "release_type": "first_release",
                "value": row.gdp_growth_saar,
                "vintage_quality": row.vintage_quality,
            } for row in regional_vintages.itertuples(index=False)]
            store.upsert_target_releases(regional_vintage_rows)
        country_vintage_path = CSV / "residual_country_gdp_first_release.csv"
        country_vintage_rows = []
        if country_vintage_path.exists():
            country_vintages = pd.read_csv(
                country_vintage_path,
                parse_dates=["target_quarter", "release_date", "vintage_date"],
            )
            country_vintage_rows = [{
                "series_id": f"country_gdp_growth_saar:{row.country_code}",
                "reference_period": row.target_quarter,
                "release_date": row.release_date,
                "vintage_date": row.vintage_date,
                "release_type": "first_release",
                "value": row.gdp_growth_saar,
                "vintage_quality": row.vintage_quality,
            } for row in country_vintages.itertuples(index=False)]
            store.upsert_target_releases(country_vintage_rows)

    manifest = {
        "schema_version": "2.0",
        "created_at": f"{information_date}T00:00:00+00:00",
        "information_date": information_date,
        "code_commit": _git_commit(),
        "store_path": str(STORE_PATH.relative_to(ROOT)),
        "catalog_sha256": file_sha256(CATALOG_PATH),
        "inputs": {
            str(panel_path.relative_to(ROOT)): file_sha256(panel_path),
            str(target_path.relative_to(ROOT)): file_sha256(target_path),
            **({
                str(regional_vintage_path.relative_to(ROOT)): file_sha256(regional_vintage_path)
            } if regional_vintage_path.exists() else {}),
            **({
                str(country_vintage_path.relative_to(ROOT)): file_sha256(country_vintage_path)
            } if country_vintage_path.exists() else {}),
        },
        "observation_count": len(observations),
        "target_release_count": (
            len(target_rows) + len(regional_vintage_rows) + len(country_vintage_rows)
        ),
        "regional_first_release_target_count": len(regional_vintage_rows),
        "country_first_release_target_count": len(country_vintage_rows),
        "vintage_quality": (
            "hybrid_true_vintage_and_release_lag_reconstruction"
            if regional_vintage_rows or country_vintage_rows else "release_lag_reconstruction"
        ),
        "first_release_target_available": False,
        "regional_first_release_target_available": bool(regional_vintage_rows),
        "country_first_release_target_available": bool(country_vintage_rows),
        "publication_note": (
            "The world target and indicator histories remain release-lag reconstructions; "
            "partial regional and country ALFRED first releases are stored under separate "
            "series IDs."
            if regional_vintage_rows or country_vintage_rows else
            "Current histories are release-lag reconstructions, not archived vintages."
        ),
    }
    with (JSON / "asof_data_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


if __name__ == "__main__":
    result = build_store()
    print(json.dumps(result, indent=2, sort_keys=True))
