"""Immutable prospective forecast snapshots and first-observed scoring.

The shadow ledger freezes the first forecast seen for each target quarter and
model role.  Later runs may add new target quarters, but never revise an
existing frozen row.  A score is similarly written once, when all seven
regional GDP blocks first appear in the pipeline for that target quarter.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SNAPSHOT_COLUMNS = [
    "snapshot_id",
    "information_date",
    "target_quarter",
    "model_role",
    "model_id",
    "prediction",
    "forecast_source",
    "source_sha256",
    "created_at",
    "snapshot_sha256",
]
SCORE_COLUMNS = [
    "score_id",
    "target_quarter",
    "model_role",
    "model_id",
    "snapshot_id",
    "prediction",
    "actual",
    "signed_error",
    "absolute_error",
    "squared_error",
    "actual_snapshot_date",
    "target_vintage",
    "component_vintage_quality",
    "score_sha256",
]


def _canonical_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _quarter_text(value: object) -> str:
    return pd.Timestamp(value).date().isoformat()


def make_snapshot_rows(
    forecasts: pd.DataFrame,
    *,
    information_date: str,
    model_role: str,
    forecast_source: str,
    source_sha256: str,
) -> pd.DataFrame:
    """Create deterministic candidate rows for one model role."""
    required = {"target_quarter", "model_id", "prediction"}
    missing = required - set(forecasts.columns)
    if missing:
        raise ValueError(f"shadow forecast columns missing: {sorted(missing)}")
    if forecasts["target_quarter"].duplicated().any():
        raise ValueError(f"duplicate target quarters for shadow role {model_role}")
    created_at = f"{pd.Timestamp(information_date).date().isoformat()}T00:00:00+00:00"
    records = []
    for row in forecasts.sort_values("target_quarter").itertuples(index=False):
        prediction = float(row.prediction)
        if not np.isfinite(prediction):
            raise ValueError("shadow predictions must be finite")
        payload = {
            "information_date": pd.Timestamp(information_date).date().isoformat(),
            "target_quarter": _quarter_text(row.target_quarter),
            "model_role": model_role,
            "model_id": str(row.model_id),
            "prediction": prediction,
            "forecast_source": forecast_source,
            "source_sha256": source_sha256,
            "created_at": created_at,
        }
        digest = _canonical_hash(payload)
        records.append({"snapshot_id": digest[:20], **payload, "snapshot_sha256": digest})
    return pd.DataFrame(records, columns=SNAPSHOT_COLUMNS)


def validate_snapshot_ledger(ledger: pd.DataFrame) -> None:
    """Fail closed if a saved row is duplicated or has been edited."""
    if ledger.empty:
        return
    missing = set(SNAPSHOT_COLUMNS) - set(ledger.columns)
    if missing:
        raise ValueError(f"shadow snapshot ledger columns missing: {sorted(missing)}")
    if ledger.duplicated(["target_quarter", "model_role"]).any():
        raise RuntimeError("shadow snapshot ledger has duplicate frozen keys")
    for record in ledger[SNAPSHOT_COLUMNS].to_dict("records"):
        payload = {key: record[key] for key in SNAPSHOT_COLUMNS[1:-1]}
        payload["prediction"] = float(payload["prediction"])
        expected = _canonical_hash(payload)
        if record["snapshot_sha256"] != expected or record["snapshot_id"] != expected[:20]:
            raise RuntimeError("immutable shadow snapshot checksum mismatch")


def append_immutable_snapshots(path: Path, candidates: pd.DataFrame) -> pd.DataFrame:
    """Append new target/role keys while preserving previously frozen rows."""
    existing = (
        pd.read_csv(path, dtype={"target_quarter": str, "information_date": str})
        if path.exists() else pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    )
    validate_snapshot_ledger(existing)
    validate_snapshot_ledger(candidates)
    frozen = {
        (row.target_quarter, row.model_role): row
        for row in existing.itertuples(index=False)
    }
    additions = []
    for row in candidates.itertuples(index=False):
        key = (row.target_quarter, row.model_role)
        prior = frozen.get(key)
        if prior is None:
            additions.append(dict(zip(SNAPSHOT_COLUMNS, row)))
        elif prior.information_date == row.information_date and (
            prior.snapshot_sha256 != row.snapshot_sha256
        ):
            raise RuntimeError("same-date shadow snapshot conflict for frozen key")
    result = pd.concat([existing, pd.DataFrame(additions)], ignore_index=True)
    result = result.reindex(columns=SNAPSHOT_COLUMNS).sort_values(
        ["target_quarter", "model_role"], ignore_index=True
    )
    validate_snapshot_ledger(result)
    result.to_csv(path, index=False)
    return result


def complete_ppp_actuals(
    targets: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    required_regions: set[str],
) -> pd.DataFrame:
    """Return PPP actuals only for quarters with all required regional blocks."""
    merged = targets.merge(
        weights[["target_quarter", "region", "ppp_weight"]],
        on=["target_quarter", "region"],
        how="inner",
        validate="one_to_one",
    )
    complete = merged.groupby("target_quarter")["region"].agg(
        lambda values: set(values) == required_regions
    )
    merged = merged[merged["target_quarter"].isin(complete[complete].index)].copy()
    merged["contribution"] = merged["gdp_growth_saar"] * merged["ppp_weight"]
    actual = merged.groupby("target_quarter", as_index=False).agg(
        actual=("contribution", "sum"),
        component_vintage_quality=(
            "vintage_quality", lambda values: "+".join(sorted(set(values)))
        ),
    )
    actual["target_quarter"] = actual["target_quarter"].map(_quarter_text)
    return actual


def _validate_score_ledger(scores: pd.DataFrame) -> None:
    if scores.empty:
        return
    missing = set(SCORE_COLUMNS) - set(scores.columns)
    if missing:
        raise ValueError(f"shadow score ledger columns missing: {sorted(missing)}")
    if scores.duplicated(["target_quarter", "model_role"]).any():
        raise RuntimeError("shadow score ledger has duplicate frozen keys")
    for record in scores[SCORE_COLUMNS].to_dict("records"):
        payload = {key: record[key] for key in SCORE_COLUMNS[1:-1]}
        for key in ("prediction", "actual", "signed_error", "absolute_error", "squared_error"):
            payload[key] = float(payload[key])
        expected = _canonical_hash(payload)
        if record["score_sha256"] != expected or record["score_id"] != expected[:20]:
            raise RuntimeError("immutable shadow score checksum mismatch")


def append_available_scores(
    path: Path,
    snapshots: pd.DataFrame,
    actuals: pd.DataFrame,
    *,
    actual_snapshot_date: str,
) -> pd.DataFrame:
    """Append a score once, preserving the first actual observed by the pipeline."""
    existing = (
        pd.read_csv(path, dtype={"target_quarter": str, "actual_snapshot_date": str})
        if path.exists() else pd.DataFrame(columns=SCORE_COLUMNS)
    )
    _validate_score_ledger(existing)
    available = snapshots.merge(actuals, on="target_quarter", how="inner", validate="many_to_one")
    frozen_keys = set(zip(existing["target_quarter"], existing["model_role"]))
    additions = []
    for row in available.itertuples(index=False):
        if (row.target_quarter, row.model_role) in frozen_keys:
            continue
        error = float(row.prediction) - float(row.actual)
        payload = {
            "target_quarter": row.target_quarter,
            "model_role": row.model_role,
            "model_id": row.model_id,
            "snapshot_id": row.snapshot_id,
            "prediction": float(row.prediction),
            "actual": float(row.actual),
            "signed_error": error,
            "absolute_error": abs(error),
            "squared_error": error ** 2,
            "actual_snapshot_date": pd.Timestamp(actual_snapshot_date).date().isoformat(),
            "target_vintage": "first_observed_pipeline_vintage",
            "component_vintage_quality": row.component_vintage_quality,
        }
        digest = _canonical_hash(payload)
        additions.append({"score_id": digest[:20], **payload, "score_sha256": digest})
    result = pd.concat([existing, pd.DataFrame(additions)], ignore_index=True)
    result = result.reindex(columns=SCORE_COLUMNS).sort_values(
        ["target_quarter", "model_role"], ignore_index=True
    )
    _validate_score_ledger(result)
    result.to_csv(path, index=False)
    return result
