"""Versioned data contracts and as-of storage for the nowcast pipeline.

The original prototype passed wide latest-vintage CSV files directly into the
models.  This module makes the information set explicit.  Values are stored in
long form with their reference period, release/vintage dates, source metadata,
and vintage quality.  All historical evaluation must query through
``AsOfStore`` so observations released after an information date cannot leak
into a fit or prediction.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd


SCHEMA_VERSION = "2.0"
VINTAGE_QUALITIES = {
    "true_vintage",
    "release_lag_reconstruction",
    "latest_vintage",
}
OBSERVATION_STATUSES = {"observed", "interpolated", "forecast"}
ESTIMATE_TYPES = {"forecast", "nowcast_partial", "nowcast_complete", "backcast"}


@dataclass(frozen=True)
class Observation:
    series_id: str
    reference_period: str
    release_date: str
    vintage_date: str
    value: float
    source: str
    frequency: str
    unit: str
    seasonal_adjustment: str
    transform_version: str
    status: str
    vintage_quality: str

    def validate(self) -> None:
        if not self.series_id or not self.source:
            raise ValueError("series_id and source are required")
        if self.vintage_quality not in VINTAGE_QUALITIES:
            raise ValueError(f"invalid vintage_quality: {self.vintage_quality}")
        if self.status not in OBSERVATION_STATUSES:
            raise ValueError(f"invalid observation status: {self.status}")
        if not np.isfinite(float(self.value)):
            raise ValueError("observation value must be finite")
        reference = pd.Timestamp(self.reference_period)
        release = pd.Timestamp(self.release_date)
        vintage = pd.Timestamp(self.vintage_date)
        if release < reference:
            raise ValueError("release_date cannot precede reference_period")
        if vintage < release and self.vintage_quality == "true_vintage":
            raise ValueError("a true vintage cannot predate its release")


@dataclass(frozen=True)
class ForecastRecord:
    run_id: str
    model_id: str
    model_version: str
    information_date: str
    target_quarter: str
    estimate_type: str
    horizon_months: int
    prediction: float
    lower_80: Optional[float]
    upper_80: Optional[float]
    lower_95: Optional[float]
    upper_95: Optional[float]
    months_available_by_series: Mapping[str, int]
    coverage_ratio: float
    vintage_quality: str
    target_vintage: str

    def validate(self) -> None:
        if self.estimate_type not in ESTIMATE_TYPES:
            raise ValueError(f"invalid estimate_type: {self.estimate_type}")
        if self.vintage_quality not in VINTAGE_QUALITIES:
            raise ValueError(f"invalid vintage_quality: {self.vintage_quality}")
        if not np.isfinite(float(self.prediction)):
            raise ValueError("prediction must be finite")
        if not 0 <= float(self.coverage_ratio) <= 1:
            raise ValueError("coverage_ratio must be between zero and one")

    def to_dict(self) -> dict:
        out = asdict(self)
        out["months_available_by_series"] = dict(self.months_available_by_series)
        return out


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimate_type_for(
    information_date: pd.Timestamp,
    target_quarter: pd.Timestamp,
    first_release_date: Optional[pd.Timestamp] = None,
    scoring_later_vintage: bool = False,
) -> str:
    """Classify a forecast without relying on whether ``actual`` is populated."""
    info = pd.Timestamp(information_date).normalize()
    q_start = pd.Timestamp(target_quarter).normalize()
    q_end = q_start + pd.offsets.QuarterEnd(startingMonth=3)
    if scoring_later_vintage and first_release_date is not None and info >= first_release_date:
        return "backcast"
    if info < q_start:
        return "forecast"
    if info <= q_end:
        return "nowcast_partial"
    return "nowcast_complete"


def horizon_months(information_date: pd.Timestamp, target_quarter: pd.Timestamp) -> int:
    info = pd.Timestamp(information_date)
    target = pd.Timestamp(target_quarter)
    return (target.year - info.year) * 12 + (target.month - info.month)


def validate_target(
    target: pd.Series,
    metadata: Mapping[str, str],
    *,
    require_level: bool = False,
) -> None:
    """Fail closed when target metadata changes the economic estimand."""
    required = {"source", "series_id", "frequency", "unit", "seasonal_adjustment", "concept"}
    missing = sorted(required - set(metadata))
    if missing:
        raise ValueError(f"target metadata missing: {', '.join(missing)}")
    if str(metadata["frequency"]).upper() != "Q":
        raise ValueError("production GDP target must be quarterly")
    sa = str(metadata["seasonal_adjustment"]).upper()
    if sa not in {"SA", "SAAR", "SEASONALLY_ADJUSTED"}:
        raise ValueError("production GDP target must be seasonally adjusted")
    concept = str(metadata["concept"]).lower()
    if "real" not in concept or "world" not in concept or "ppp" not in concept:
        raise ValueError("target must be real, world, and PPP-weighted")
    if "annual_interpolated" in concept or metadata.get("construction") == "annual_to_quarterly":
        raise ValueError("annual-to-quarterly GDP interpolation is prohibited")
    if require_level and "level" not in str(metadata["unit"]).lower():
        raise ValueError("a validated quarterly GDP level is required")
    values = pd.to_numeric(target, errors="coerce")
    if target.index.has_duplicates or not target.index.is_monotonic_increasing:
        raise ValueError("GDP target periods must be unique and sorted")
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("GDP target contains missing or non-finite observations")
    if len(values) < 20:
        raise ValueError("GDP target has insufficient quarterly coverage")
    if "growth" in str(metadata["unit"]).lower() and values.abs().max() > 150:
        raise ValueError("GDP growth target is outside the plausible validation range")


def derive_growth_rates(level: pd.Series) -> pd.DataFrame:
    """Derive the three public growth measures from a validated SA level."""
    level = pd.to_numeric(level, errors="raise").sort_index()
    if (level <= 0).any():
        raise ValueError("GDP levels must be positive")
    qoq = level.pct_change() * 100
    return pd.DataFrame(
        {
            "gdp_growth_qoq": qoq,
            "gdp_growth_saar": ((level / level.shift(1)) ** 4 - 1) * 100,
            "gdp_growth_yoy": level.pct_change(4) * 100,
        },
        index=level.index,
    )


class AsOfStore:
    """SQLite-backed observation store with release-date-gated queries."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self._create_schema()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "AsOfStore":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS observations (
                series_id TEXT NOT NULL,
                reference_period TEXT NOT NULL,
                release_date TEXT NOT NULL,
                vintage_date TEXT NOT NULL,
                value REAL NOT NULL,
                source TEXT NOT NULL,
                frequency TEXT NOT NULL,
                unit TEXT NOT NULL,
                seasonal_adjustment TEXT NOT NULL,
                transform_version TEXT NOT NULL,
                status TEXT NOT NULL,
                vintage_quality TEXT NOT NULL,
                PRIMARY KEY (series_id, reference_period, vintage_date)
            );
            CREATE INDEX IF NOT EXISTS observations_asof
                ON observations(series_id, release_date, vintage_date);
            CREATE TABLE IF NOT EXISTS target_releases (
                series_id TEXT NOT NULL,
                reference_period TEXT NOT NULL,
                release_date TEXT NOT NULL,
                vintage_date TEXT NOT NULL,
                release_type TEXT NOT NULL,
                value REAL NOT NULL,
                vintage_quality TEXT NOT NULL,
                PRIMARY KEY (series_id, reference_period, release_type, vintage_date)
            );
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            ("schema_version", SCHEMA_VERSION),
        )
        self.connection.commit()

    def replace_observations(self, rows: Iterable[Observation]) -> None:
        payload = []
        for row in rows:
            row.validate()
            payload.append(tuple(asdict(row).values()))
        self.connection.execute("DELETE FROM observations")
        self.connection.executemany(
            """
            INSERT INTO observations(
                series_id, reference_period, release_date, vintage_date, value,
                source, frequency, unit, seasonal_adjustment, transform_version,
                status, vintage_quality
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.connection.commit()

    def replace_target_releases(self, rows: Iterable[Mapping]) -> None:
        self.connection.execute("DELETE FROM target_releases")
        self.upsert_target_releases(rows)

    def upsert_target_releases(self, rows: Iterable[Mapping]) -> None:
        """Insert or update target releases without deleting other target series."""
        payload = []
        for row in rows:
            quality = row["vintage_quality"]
            if quality not in VINTAGE_QUALITIES:
                raise ValueError(f"invalid target vintage quality: {quality}")
            payload.append(
                (
                    row["series_id"],
                    pd.Timestamp(row["reference_period"]).date().isoformat(),
                    pd.Timestamp(row["release_date"]).date().isoformat(),
                    pd.Timestamp(row["vintage_date"]).date().isoformat(),
                    row["release_type"],
                    float(row["value"]),
                    quality,
                )
            )
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO target_releases(
                series_id, reference_period, release_date, vintage_date,
                release_type, value, vintage_quality
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.connection.commit()

    def asof_long(self, information_date: pd.Timestamp, series_ids: Optional[Iterable[str]] = None) -> pd.DataFrame:
        info = pd.Timestamp(information_date).date().isoformat()
        params: list = [info, info]
        series_clause = ""
        if series_ids:
            ids = list(series_ids)
            series_clause = f" AND series_id IN ({','.join('?' for _ in ids)})"
            params.extend(ids)
        query = f"""
            WITH eligible AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY series_id, reference_period
                    ORDER BY vintage_date DESC
                ) AS vintage_rank
                FROM observations
                WHERE release_date <= ? AND vintage_date <= ? {series_clause}
            )
            SELECT * FROM eligible WHERE vintage_rank = 1
            ORDER BY reference_period, series_id
        """
        return pd.read_sql_query(query, self.connection, params=params, parse_dates=["reference_period", "release_date", "vintage_date"])

    def panel_asof(self, information_date: pd.Timestamp, series_ids: Iterable[str]) -> pd.DataFrame:
        ids = list(series_ids)
        long = self.asof_long(information_date, ids)
        if long.empty:
            return pd.DataFrame(columns=ids, dtype=float)
        panel = long.pivot(index="reference_period", columns="series_id", values="value")
        return panel.reindex(columns=ids).sort_index()

    def target_asof(self, information_date: pd.Timestamp, series_id: str, release_type: str) -> pd.Series:
        info = pd.Timestamp(information_date).date().isoformat()
        query = """
            WITH eligible AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY reference_period
                    ORDER BY vintage_date DESC
                ) AS vintage_rank
                FROM target_releases
                WHERE series_id = ? AND release_type = ?
                  AND release_date <= ? AND vintage_date <= ?
            )
            SELECT reference_period, value FROM eligible
            WHERE vintage_rank = 1 ORDER BY reference_period
        """
        frame = pd.read_sql_query(
            query,
            self.connection,
            params=(series_id, release_type, info, info),
            parse_dates=["reference_period"],
        )
        if frame.empty:
            return pd.Series(dtype=float, name=series_id)
        return frame.set_index("reference_period")["value"].rename(series_id)

    def latest_target(self, series_id: str, release_type: str = "latest_revised") -> pd.Series:
        query = """
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY reference_period
                    ORDER BY vintage_date DESC
                ) AS vintage_rank
                FROM target_releases
                WHERE series_id = ? AND release_type = ?
            )
            SELECT reference_period, value FROM ranked
            WHERE vintage_rank = 1 ORDER BY reference_period
        """
        frame = pd.read_sql_query(query, self.connection, params=(series_id, release_type), parse_dates=["reference_period"])
        if frame.empty:
            return pd.Series(dtype=float, name=series_id)
        return frame.set_index("reference_period")["value"].rename(series_id)


def load_catalog(path: Path | str) -> dict:
    with Path(path).open() as handle:
        catalog = json.load(handle)
    if catalog.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported series-catalog schema")
    for series_id, spec in catalog.get("series", {}).items():
        required = {"source", "provider_series_id", "frequency", "unit", "seasonal_adjustment", "transform_version", "release_lag_days", "geographic_coverage"}
        missing = required - set(spec)
        if missing:
            raise ValueError(f"catalog entry {series_id} missing {sorted(missing)}")
    return catalog
