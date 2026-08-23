import json

import numpy as np
import pandas as pd
import pytest

from data_contracts import (
    AsOfStore,
    ForecastRecord,
    Observation,
    derive_growth_rates,
    estimate_type_for,
    validate_target,
)


def observation(value=1.0, release="2020-02-15", vintage="2020-02-15"):
    return Observation(
        series_id="x", reference_period="2020-01-01", release_date=release,
        vintage_date=vintage, value=value, source="test", frequency="M", unit="index",
        seasonal_adjustment="SA", transform_version="v1", status="observed",
        vintage_quality="release_lag_reconstruction",
    )


def test_asof_store_never_exposes_future_release_and_selects_available_vintage(tmp_path):
    early = observation(value=1.0, release="2020-02-15", vintage="2020-02-15")
    revised = observation(value=2.0, release="2020-02-15", vintage="2020-03-15")
    with AsOfStore(tmp_path / "asof.sqlite") as store:
        store.replace_observations([early, revised])
        assert store.panel_asof(pd.Timestamp("2020-02-14"), ["x"]).empty
        assert store.panel_asof(pd.Timestamp("2020-02-20"), ["x"]).iloc[0, 0] == 1.0
        assert store.panel_asof(pd.Timestamp("2020-03-20"), ["x"]).iloc[0, 0] == 2.0


def test_target_release_upsert_preserves_other_target_series(tmp_path):
    global_row = {
        "series_id": "global", "reference_period": "2020-01-01",
        "release_date": "2020-04-30", "vintage_date": "2020-04-30",
        "release_type": "latest_revised", "value": 2.0,
        "vintage_quality": "release_lag_reconstruction",
    }
    regional_row = {
        "series_id": "regional_gdp_growth_saar:japan",
        "reference_period": "2020-01-01", "release_date": "2020-05-18",
        "vintage_date": "2020-05-18", "release_type": "first_release",
        "value": -1.5, "vintage_quality": "true_vintage",
    }
    with AsOfStore(tmp_path / "asof.sqlite") as store:
        store.replace_target_releases([global_row])
        store.upsert_target_releases([regional_row])
        assert store.latest_target("global", "latest_revised").iloc[0] == 2.0
        assert store.latest_target(
            "regional_gdp_growth_saar:japan", "first_release"
        ).iloc[0] == -1.5


def test_observation_rejects_bad_quality_and_nonfinite():
    with pytest.raises(ValueError):
        Observation(**{**observation().__dict__, "vintage_quality": "invented"}).validate()
    with pytest.raises(ValueError):
        observation(value=np.nan).validate()


def target_metadata(**changes):
    base = {
        "source": "test", "series_id": "world", "frequency": "Q",
        "unit": "annualized_qoq_growth_percent", "seasonal_adjustment": "SAAR",
        "concept": "real world PPP-weighted quarterly GDP growth",
    }
    base.update(changes)
    return base


def test_target_validation_fails_closed_on_frequency_and_annual_interpolation():
    target = pd.Series(np.linspace(1, 3, 24), index=pd.date_range("2000-01-01", periods=24, freq="QS"))
    validate_target(target, target_metadata())
    with pytest.raises(ValueError):
        validate_target(target, target_metadata(frequency="A"))
    with pytest.raises(ValueError):
        validate_target(target, target_metadata(construction="annual_to_quarterly"))


def test_growth_rate_derivation():
    level = pd.Series([100, 101, 102, 103, 104], index=pd.date_range("2020-01-01", periods=5, freq="QS"))
    growth = derive_growth_rates(level)
    assert growth.loc[level.index[1], "gdp_growth_qoq"] == pytest.approx(1.0)
    assert growth.loc[level.index[4], "gdp_growth_yoy"] == pytest.approx(4.0)


@pytest.mark.parametrize("info,target,expected", [
    ("2020-12-31", "2021-01-01", "forecast"),
    ("2021-02-01", "2021-01-01", "nowcast_partial"),
    ("2021-04-15", "2021-01-01", "nowcast_complete"),
    ("2021-05-15", "2021-01-01", "backcast"),
])
def test_estimate_type_classification(info, target, expected):
    result = estimate_type_for(pd.Timestamp(info), pd.Timestamp(target), pd.Timestamp("2021-05-01"), scoring_later_vintage=expected == "backcast")
    assert result == expected


def test_forecast_record_contract():
    record = ForecastRecord(
        run_id="r", model_id="m", model_version="1", information_date="2021-02-01",
        target_quarter="2021-01-01", estimate_type="nowcast_partial", horizon_months=-1,
        prediction=3.0, lower_80=2.0, upper_80=4.0, lower_95=1.0, upper_95=5.0,
        months_available_by_series={"x": 1}, coverage_ratio=1 / 3,
        vintage_quality="release_lag_reconstruction", target_vintage="first_release",
    )
    record.validate()
    assert record.to_dict()["months_available_by_series"] == {"x": 1}
