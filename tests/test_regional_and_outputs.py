import json
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pytest

from regional_model import (
    REQUIRED_REGIONS,
    aggregate_regional_nowcasts,
    annualize_qoq_growth,
    architecture_disagreement,
    build_grouped_ppp_weights,
    derive_residual_growth,
    quarterly_ppp_weights,
    regional_ar1_forecasts,
    regional_cli_bridge_forecasts,
    regional_matched_origin_backtest,
    regional_multi_indicator_forecasts,
    summarize_regional_backtest,
    validate_regional_targets,
)
from regional_shadow import (
    append_available_scores,
    append_immutable_snapshots,
    make_snapshot_rows,
)


ROOT = Path(__file__).resolve().parents[1]


def test_regional_aggregation_requires_complete_ppp_weights():
    quarter = "2026-04-01"
    forecasts = pd.DataFrame({"target_quarter": quarter, "region": sorted(REQUIRED_REGIONS), "prediction": range(1, 8)})
    weights = pd.DataFrame({"target_quarter": quarter, "region": sorted(REQUIRED_REGIONS), "ppp_weight": [1 / 7] * 7})
    result = aggregate_regional_nowcasts(forecasts, weights)
    assert result.loc[0, "prediction"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        aggregate_regional_nowcasts(forecasts.iloc[:-1], weights.iloc[:-1])


def test_architecture_disagreement_is_explicit():
    top = pd.DataFrame({"target_quarter": ["2026-04-01"], "prediction": [3.0]})
    bottom = pd.DataFrame({"target_quarter": ["2026-04-01"], "prediction": [4.25]})
    assert architecture_disagreement(top, bottom).loc[0, "architecture_disagreement"] == pytest.approx(1.25)


def test_grouped_ppp_weights_are_exhaustive_and_use_conservative_lag():
    components = pd.DataFrame({
        "world": [100.0, 110.0, 120.0],
        "oecd": [45.0, 49.5, 54.0],
        "united_states": [20.0, 22.0, 24.0],
        "euro_area": [15.0, 16.5, 18.0],
        "china": [18.0, 19.8, 21.6],
        "india": [7.0, 7.7, 8.4],
        "japan": [5.0, 5.5, 6.0],
    }, index=[2020, 2021, 2022])
    annual = build_grouped_ppp_weights(components)
    assert set(annual["region"]) == REQUIRED_REGIONS
    assert annual.groupby("weight_year")["ppp_weight"].sum().to_numpy() == pytest.approx([1, 1, 1])
    quarterly = quarterly_ppp_weights(annual, ["2022-01-01", "2024-01-01"], lag_years=2)
    years = quarterly.groupby("target_quarter")["weight_reference_year"].first().tolist()
    assert years == [2020, 2022]


def test_residual_growth_recovers_mutually_exclusive_component():
    index = pd.date_range("2024-01-01", periods=4, freq="QS")
    component_qoq = pd.DataFrame({"named": [2.0] * 4}, index=index)
    residual_qoq = pd.Series([1.0] * 4, index=index)
    aggregate_qoq = component_qoq["named"] * 0.4 + residual_qoq * 0.6
    result = derive_residual_growth(
        annualize_qoq_growth(aggregate_qoq),
        component_qoq.apply(annualize_qoq_growth),
        pd.DataFrame({"named": [0.4] * 4}, index=index),
        pd.Series([1.0] * 4, index=index),
        pd.Series([0.6] * 4, index=index),
    )
    assert result.to_numpy() == pytest.approx(annualize_qoq_growth(residual_qoq).to_numpy())


def _regional_targets(regions=("united_states", "japan"), *, start="2015-01-01", periods=24):
    rows = []
    for region_number, region in enumerate(regions):
        for i, quarter in enumerate(pd.date_range(start, periods=periods, freq="QS")):
            rows.append({
                "target_quarter": quarter,
                "region": region,
                "gdp_growth_saar": 2.0 + region_number + 0.1 * i,
                "source": "test",
                "series_id": f"{region}_gdp",
                "seasonal_adjustment": "SAAR",
                "vintage_quality": "latest_vintage",
            })
    return pd.DataFrame(rows)


def test_regional_target_discovery_can_be_partial_but_aggregation_cannot():
    targets = _regional_targets()
    report = validate_regional_targets(targets, require_complete=False)
    assert report["complete"] is False
    assert "china" in report["missing_regions"]
    with pytest.raises(ValueError):
        validate_regional_targets(targets)


def test_regional_ar1_benchmark_is_explicit_and_finite():
    forecasts = regional_ar1_forecasts(_regional_targets(), ["2021-01-01", "2021-04-01"])
    assert set(forecasts["region"]) == {"united_states", "japan"}
    assert forecasts["prediction"].map(pd.notna).all()
    assert forecasts["model_id"].eq("regional_ar1_ppp_benchmark_v1").all()


def test_shadow_snapshot_ledger_is_idempotent_and_detects_edits(tmp_path):
    source = pd.DataFrame({
        "target_quarter": ["2027-01-01"],
        "model_id": ["test_model"],
        "prediction": [3.25],
    })
    candidates = make_snapshot_rows(
        source,
        information_date="2026-08-21",
        model_role="regional_selected",
        forecast_source="test.csv",
        source_sha256="a" * 64,
    )
    path = tmp_path / "shadow.csv"
    first = append_immutable_snapshots(path, candidates)
    second = append_immutable_snapshots(path, candidates)
    assert len(first) == len(second) == 1
    edited = pd.read_csv(path)
    edited.loc[0, "prediction"] = 9.0
    edited.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        append_immutable_snapshots(path, candidates)


def test_shadow_score_preserves_first_pipeline_observed_actual(tmp_path):
    snapshots = make_snapshot_rows(
        pd.DataFrame({
            "target_quarter": ["2027-01-01"],
            "model_id": ["test_model"],
            "prediction": [3.25],
        }),
        information_date="2026-08-21",
        model_role="regional_selected",
        forecast_source="test.csv",
        source_sha256="a" * 64,
    )
    path = tmp_path / "scores.csv"
    actuals = pd.DataFrame({
        "target_quarter": ["2027-01-01"],
        "actual": [2.75],
        "component_vintage_quality": ["latest_vintage"],
    })
    first = append_available_scores(
        path, snapshots, actuals, actual_snapshot_date="2027-03-15"
    )
    revised = actuals.assign(actual=8.0)
    second = append_available_scores(
        path, snapshots, revised, actual_snapshot_date="2027-04-15"
    )
    assert len(first) == len(second) == 1
    assert second.loc[0, "actual"] == pytest.approx(2.75)
    assert second.loc[0, "absolute_error"] == pytest.approx(0.5)
    assert second.loc[0, "target_vintage"] == "first_observed_pipeline_vintage"


def test_regional_cli_bridge_is_release_gated_and_complete():
    targets = _regional_targets(sorted(REQUIRED_REGIONS))
    rows = []
    for region_number, region in enumerate(sorted(REQUIRED_REGIONS)):
        for month_number, month in enumerate(pd.date_range("2014-01-01", "2021-01-01", freq="MS")):
            rows.append({
                "reference_month": month,
                "release_date": month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10),
                "region": region,
                "member": f"member_{region}",
                "cli_level": 99.0 + 0.01 * month_number + 0.05 * region_number,
            })
    forecasts = regional_cli_bridge_forecasts(
        targets,
        pd.DataFrame(rows),
        ["2021-01-01", "2021-04-01"],
        pd.Timestamp("2021-02-01"),
    )
    assert len(forecasts) == 14
    assert set(forecasts["region"]) == REQUIRED_REGIONS
    assert forecasts["prediction"].map(pd.notna).all()
    assert forecasts["model_id"].eq("regional_cli_bridge_v1").all()
    assert pd.to_datetime(forecasts["indicator_release_date"]).le(pd.Timestamp("2021-02-01")).all()
    assert pd.to_datetime(forecasts["indicator_last_month"]).max() == pd.Timestamp("2020-12-01")


def test_regional_matched_origin_backtest_uses_identical_information_sets():
    targets = _regional_targets(
        sorted(REQUIRED_REGIONS), start="2010-01-01", periods=44
    )
    indicator_rows = []
    for region_number, region in enumerate(sorted(REQUIRED_REGIONS)):
        for month_number, month in enumerate(pd.date_range("2009-01-01", "2020-12-01", freq="MS")):
            indicator_rows.append({
                "reference_month": month,
                "release_date": month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10),
                "region": region,
                "member": f"member_{region}",
                "cli_level": 99.0 + 0.01 * month_number + 0.05 * region_number,
            })
    weights = pd.DataFrame([
        {"target_quarter": quarter, "region": region, "ppp_weight": 1 / 7,
         "ppp_weight_version": "test_equal_weight"}
        for quarter in pd.date_range("2010-01-01", "2020-10-01", freq="QS")
        for region in sorted(REQUIRED_REGIONS)
    ])
    regional, aggregate = regional_matched_origin_backtest(
        targets,
        pd.DataFrame(indicator_rows),
        weights,
        evaluation_start="2018-01-01",
    )
    assert len(regional) == 84
    assert len(aggregate) == 12
    assert pd.to_datetime(regional["information_date"]).eq(
        pd.to_datetime(regional["target_quarter"]) + pd.Timedelta(days=44)
    ).all()
    assert pd.to_datetime(regional["target_data_cutoff"]).eq(
        pd.to_datetime(regional["target_quarter"]) - pd.DateOffset(months=6)
    ).all()
    assert pd.to_datetime(regional["indicator_release_date"]).le(
        pd.to_datetime(regional["information_date"])
    ).all()
    expected_actual = regional.groupby("target_quarter")["actual"].mean().to_numpy()
    assert aggregate["actual"].to_numpy() == pytest.approx(expected_actual)
    summary = summarize_regional_backtest(
        regional, aggregate, minimum_quarters=8, bootstrap_repetitions=100
    )
    assert summary["evaluation_quarters"] == 12
    assert len(summary["comparisons"]) == 8
    assert isinstance(summary["promotion_gate"]["passed"], bool)


def test_multi_indicator_bridge_preserves_missing_country_blocks_and_shrinks_to_ar1():
    targets = _regional_targets(sorted(REQUIRED_REGIONS))
    rows = []
    for region_number, region in enumerate(sorted(REQUIRED_REGIONS)):
        for month_number, month in enumerate(pd.date_range("2014-01-01", "2021-01-01", freq="MS")):
            indicators = ["cli"] if region == "china" else ["cli", "industrial_production", "retail_activity"]
            for indicator in indicators:
                rows.append({
                    "reference_month": month,
                    "release_date": month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10),
                    "region": region,
                    "member": f"member_{region}",
                    "indicator": indicator,
                    "value": (
                        99.0 + 0.01 * month_number + 0.05 * region_number
                        if indicator == "cli" else 90.0 + 0.1 * month_number
                    ),
                })
    forecasts = regional_multi_indicator_forecasts(
        targets,
        pd.DataFrame(rows),
        ["2021-01-01", "2021-04-01"],
        pd.Timestamp("2021-02-01"),
        model_id="test_multi",
        feature_types=["cli", "industrial_production", "retail_activity"],
    )
    assert len(forecasts) == 14
    assert forecasts["prediction"].map(pd.notna).all()
    assert forecasts["model_id"].eq("test_multi").all()
    assert forecasts.loc[forecasts["region"] == "china", "indicator_types"].eq("cli").all()
    assert forecasts.loc[forecasts["region"] != "china", "indicator_types"].str.contains(
        "industrial_production"
    ).all()
    attribution_columns = [column for column in forecasts if column.startswith("attr_")]
    assert len(attribution_columns) == 9
    assert forecasts[attribution_columns].sum(axis=1).to_numpy() == pytest.approx(
        forecasts["prediction"].to_numpy()
    )


def test_checked_in_regional_artifacts_are_complete_and_weights_are_exhaustive():
    status = json.loads((ROOT / "json" / "regional_model_status.json").read_text())
    weights = pd.read_csv(ROOT / "csv" / "regional_ppp_weights.csv")
    targets = pd.read_csv(ROOT / "csv" / "regional_gdp_growth.csv")
    comparison = pd.read_csv(ROOT / "csv" / "regional_comparison.csv")
    indicator_panel = pd.read_csv(ROOT / "csv" / "regional_indicator_panel.csv")
    candidate = pd.read_csv(ROOT / "csv" / "regional_cli_bridge_forecasts.csv")
    regional_backtest = pd.read_csv(ROOT / "csv" / "regional_backtest.csv")
    aggregate_backtest = pd.read_csv(ROOT / "csv" / "regional_backtest_aggregate.csv")
    backtest_summary = json.loads((ROOT / "json" / "regional_backtest_summary.json").read_text())
    activity_panel = pd.read_csv(ROOT / "csv" / "regional_activity_panel.csv")
    activity_backtest = pd.read_csv(ROOT / "csv" / "regional_activity_backtest.csv")
    activity_aggregate = pd.read_csv(ROOT / "csv" / "regional_activity_backtest_aggregate.csv")
    activity_summary = json.loads((ROOT / "json" / "regional_activity_backtest_summary.json").read_text())
    activity_comparison = pd.read_csv(ROOT / "csv" / "regional_activity_comparison.csv")
    activity_forecasts = pd.read_csv(ROOT / "csv" / "regional_activity_forecasts.csv")
    shadow_forecasts = pd.read_csv(ROOT / "csv" / "regional_shadow_forecasts.csv")
    shadow_scores = pd.read_csv(ROOT / "csv" / "regional_shadow_scores.csv")
    shadow_status = json.loads((ROOT / "json" / "regional_shadow_status.json").read_text())
    first_release = pd.read_csv(ROOT / "csv" / "regional_gdp_first_release.csv")
    first_release_backtest = pd.read_csv(
        ROOT / "csv" / "regional_activity_backtest_first_release.csv"
    )
    vintage_status = json.loads(
        (ROOT / "json" / "regional_gdp_vintage_status.json").read_text()
    )
    residual_countries = pd.read_csv(
        ROOT / "csv" / "residual_country_gdp_first_release.csv"
    )
    residual_groups = pd.read_csv(
        ROOT / "csv" / "residual_group_first_release_proxies.csv"
    )
    residual_backtest = pd.read_csv(
        ROOT / "csv" / "residual_group_backtest_first_release.csv"
    )
    residual_status = json.loads(
        (ROOT / "json" / "residual_vintage_status.json").read_text()
    )
    financial_catalog = json.loads(
        (ROOT / "json" / "regional_financial_conditions_catalog.json").read_text()
    )
    financial_panel = pd.read_csv(ROOT / "csv" / "regional_financial_panel.csv")
    financial_panel_status = json.loads(
        (ROOT / "json" / "regional_financial_panel_status.json").read_text()
    )
    financial_backtest = pd.read_csv(ROOT / "csv" / "regional_financial_backtest.csv")
    financial_summary = json.loads(
        (ROOT / "json" / "regional_financial_backtest_summary.json").read_text()
    )
    credit_panel = pd.read_csv(ROOT / "csv" / "regional_credit_market_panel.csv")
    credit_panel_status = json.loads(
        (ROOT / "json" / "regional_credit_market_panel_status.json").read_text()
    )
    credit_backtest = pd.read_csv(ROOT / "csv" / "regional_credit_market_backtest.csv")
    credit_aggregate = pd.read_csv(
        ROOT / "csv" / "regional_credit_market_backtest_aggregate.csv"
    )
    credit_summary = json.loads(
        (ROOT / "json" / "regional_credit_market_backtest_summary.json").read_text()
    )
    provider_attestation = json.loads(
        (ROOT / "json" / "provider_attestation_status.json").read_text()
    )
    country_backtest = pd.read_csv(ROOT / "csv" / "country_activity_backtest.csv")
    country_forecasts = pd.read_csv(ROOT / "csv" / "country_activity_forecasts.csv")
    country_status = json.loads(
        (ROOT / "json" / "country_activity_status.json").read_text()
    )
    country_extension = pd.read_csv(ROOT / "csv" / "country_indicator_extension.csv")
    country_extension_status = json.loads(
        (ROOT / "json" / "country_indicator_extension_status.json").read_text()
    )
    assert status["aggregation_eligible"] is True
    assert status["bottom_up_forecast_emitted"] is True
    assert status["target_validation"]["missing_regions"] == []
    assert status["aggregation_incompatible_regions"] == []
    assert set(targets["region"]) == REQUIRED_REGIONS
    assert set(targets["seasonal_adjustment"]) == {"SAAR"}
    assert weights.groupby("target_quarter")["ppp_weight"].sum().to_numpy() == pytest.approx(1.0)
    contribution_columns = [column for column in comparison if column.endswith("_contribution")]
    assert comparison[contribution_columns].sum(axis=1).to_numpy() == pytest.approx(
        comparison["bottom_up_prediction"].to_numpy()
    )
    assert comparison["architecture_disagreement"].to_numpy() == pytest.approx(
        comparison["signed_difference"].abs().to_numpy()
    )
    assert status["regional_indicator_candidate"]["promoted"] is False
    assert status["regional_indicator_candidate"]["model_id"] == "regional_cli_bridge_v1"
    assert set(indicator_panel["region"]) == REQUIRED_REGIONS
    assert set(candidate["region"]) == REQUIRED_REGIONS
    assert candidate["model_id"].eq("regional_cli_bridge_v1").all()
    assert pd.to_datetime(candidate["indicator_release_date"]).le(
        pd.Timestamp(status["information_date"])
    ).all()
    evaluation_quarters = regional_backtest["target_quarter"].nunique()
    assert evaluation_quarters >= 21
    assert len(regional_backtest) == evaluation_quarters * len(REQUIRED_REGIONS)
    assert len(aggregate_backtest) == evaluation_quarters
    assert backtest_summary["promotion_gate"]["passed"] is False
    assert status["regional_indicator_candidate"]["matched_origin_backtest_complete"] is True
    assert status["regional_indicator_candidate"]["promoted"] is False
    assert status["regional_indicator_candidate"]["evaluation_quarters"] == evaluation_quarters
    assert pd.to_datetime(regional_backtest["indicator_release_date"]).le(
        pd.to_datetime(regional_backtest["information_date"])
    ).all()
    assert set(activity_panel["indicator"]) == {"cli", "industrial_production", "retail_activity"}
    china_activity = activity_panel[
        (activity_panel["region"] == "china")
        & activity_panel["indicator"].isin(["industrial_production", "retail_activity"])
    ]
    assert set(china_activity["indicator"]) == {"industrial_production", "retail_activity"}
    assert china_activity["source"].eq("haver").all()
    assert set(china_activity["series_id"]) == {
        "H924D@EMERGE", "H924TRS/H924PC@EMERGE"
    }
    assert china_activity["value"].gt(0).all()
    activity_panel_status = json.loads(
        (ROOT / "json" / "regional_activity_panel_status.json").read_text()
    )
    for indicator in ["industrial_production", "retail_activity"]:
        china_coverage = activity_panel_status["coverage"]["china"][indicator]
        assert china_coverage["available_members"] == ["CHN"]
        assert china_coverage["missing_members"] == []
    assert len(activity_backtest) == evaluation_quarters * 3 * len(REQUIRED_REGIONS)
    assert len(activity_aggregate) == evaluation_quarters * 3
    assert activity_summary["selected_model_id"] == "regional_cli_ip_retail_shrunk_v2"
    assert activity_summary["selected_promotion_gate"]["passed"] is True
    assert status["regional_multi_indicator_candidate"]["promoted"] is True
    assert status["regional_multi_indicator_candidate"]["displayed_regional_model_id"] == (
        "regional_cli_ip_retail_shrunk_v2"
    )
    activity_contributions = [column for column in activity_comparison if column.endswith("_contribution")]
    assert activity_comparison[activity_contributions].sum(axis=1).to_numpy() == pytest.approx(
        activity_comparison["bottom_up_prediction"].to_numpy()
    )
    predictive_attributions = [
        column for column in activity_forecasts if column.startswith("attr_")
    ]
    assert len(predictive_attributions) == 9
    assert activity_forecasts[predictive_attributions].sum(axis=1).to_numpy() == pytest.approx(
        activity_forecasts["prediction"].to_numpy()
    )
    assert len(shadow_forecasts) >= 9
    assert len(shadow_forecasts) == shadow_status["frozen_forecast_rows"]
    assert shadow_forecasts.duplicated(["target_quarter", "model_role"]).sum() == 0
    assert set(shadow_forecasts["model_role"]) == {
        "top_down", "regional_selected", "regional_ar1"
    }
    assert shadow_forecasts.groupby("target_quarter")["model_role"].nunique().eq(3).all()
    assert shadow_forecasts["snapshot_sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert shadow_scores.empty
    assert shadow_status["state"] == "shadow_monitoring"
    assert shadow_status["completed_complete_quarters"] == 0
    assert shadow_status["required_complete_quarters"] == 8
    assert shadow_status["calendar_bound"] is True
    assert shadow_status["minimum_completion_target_quarter"] == "2028-04-01"
    assert shadow_status["validated"] is False
    assert status["regional_prospective_shadow"]["validated"] is False
    assert len(first_release) == 193
    assert set(first_release["region"]) == {
        "united_states", "euro_area", "india", "japan"
    }
    assert first_release["vintage_quality"].eq("true_vintage").all()
    assert pd.to_datetime(first_release["release_date"]).eq(
        pd.to_datetime(first_release["vintage_date"])
    ).all()
    assert pd.to_datetime(first_release["release_date"]).le(
        pd.Timestamp(vintage_status["information_date"])
    ).all()
    assert len(first_release_backtest) >= 72
    assert first_release_backtest["geographic_match"].eq("exact").sum() >= 63
    assert vintage_status["eligible_for_ppp_aggregate_scoring"] is False
    assert vintage_status["exact_match_regions"] == [
        "india", "japan", "united_states"
    ]
    assert status["regional_first_release_targets"][
        "eligible_for_ppp_aggregate_scoring"
    ] is False
    assert len(residual_countries) == 1150
    assert residual_countries["vintage_quality"].eq("true_vintage").all()
    assert pd.to_datetime(residual_countries["release_date"]).le(
        pd.Timestamp(residual_status["information_date"])
    ).all()
    assert len(residual_groups) == 42
    assert len(residual_backtest) == 42
    residual_comparisons = {
        item["region"]: item for item in residual_status["comparisons"]
    }
    assert residual_comparisons["other_advanced"][
        "coverage_passed_all_quarters"
    ] is True
    assert residual_comparisons["other_advanced"][
        "relative_mae_improvement_percent"
    ] > 0
    assert residual_comparisons["other_emerging"][
        "coverage_passed_all_quarters"
    ] is False
    assert residual_status["china"]["status"] == "unavailable"
    assert residual_status["eligible_for_ppp_aggregate_scoring"] is False
    assert status["residual_first_release_proxies"][
        "coverage_qualified_regions"
    ] == ["other_advanced"]
    assert financial_catalog["model_use"] == (
        "not_in_selected_model_or_frozen_shadow_forecasts"
    )
    assert len(financial_catalog["verified_series"]) == 14
    assert financial_catalog["discovery_result"]["bis_policy_rate_coverage"] == (
        "14_of_14_planned_members"
    )
    assert financial_catalog["development_gate"]["ready_for_model_selection"] is False
    assert financial_panel_status["member_count"] == 14
    assert set(financial_panel["region"]) == REQUIRED_REGIONS
    assert financial_panel["indicator"].eq("financial_conditions").all()
    assert financial_panel["transform"].eq(
        "sign_flipped_3m_policy_rate_change"
    ).all()
    assert len(financial_backtest) == evaluation_quarters * len(REQUIRED_REGIONS)
    assert financial_summary["development_gate"]["passed"] is False
    assert financial_summary["governance"]["selected_model_changed"] is False
    aggregate_financial = next(
        item for item in financial_summary["comparisons"]
        if item["scope"] == "ppp_aggregate"
    )
    assert aggregate_financial["relative_mae_improvement_percent"] < 0
    assert len(credit_panel) >= 2478
    assert set(credit_panel["region"]) == REQUIRED_REGIONS
    assert credit_panel_status["dimensions"] == [
        "corporate_credit_spread", "market_volatility"
    ]
    assert credit_panel_status["release_lag_days"] == 1
    assert len(credit_backtest) == evaluation_quarters * len(REQUIRED_REGIONS)
    assert len(credit_aggregate) == evaluation_quarters
    assert credit_summary["development_gate"]["passed"] is False
    aggregate_credit = next(
        item for item in credit_summary["comparisons"]
        if item["scope"] == "ppp_aggregate"
    )
    assert aggregate_credit["relative_mae_improvement_percent"] < 0
    assert provider_attestation["target_attestation"]["country_true_vintage_rows"] == 1150
    assert provider_attestation["indicator_attestation"]["regional_activity"][
        "sources"
    ] == ["haver", "oecd"]
    assert provider_attestation["indicator_attestation"]["regional_activity"][
        "china"
    ]["industrial_production"]["provider_series_ids"] == ["H924D@EMERGE"]
    assert provider_attestation["coverage_attestation"][
        "seven_region_first_release_aggregate_available"
    ] is False
    assert provider_attestation["prospective_attestation"][
        "completed_complete_quarters"
    ] == 0
    assert country_extension_status["regional_aggregation_changed"] is False
    assert country_extension_status["frozen_shadow_forecasts_changed"] is False
    assert len(country_extension) >= 6193
    assert set(country_extension_status["available_countries"]) == {
        "CHE", "CHL", "COL", "CZE", "DNK", "HUN", "ISL", "ISR",
        "NOR", "POL", "SWE",
    }
    assert country_status["country_count"] == 18
    assert country_status["regional_aggregation_changed"] is False
    assert country_status["frozen_shadow_forecasts_changed"] is False
    assert len(country_backtest) == 384
    assert len(country_forecasts) == 72
    assert set(country_status["excluded_countries"]) == {"COL", "CRI", "ISL", "NZL"}
    assert country_status["governance"]["passing_count"] == len(
        country_status["governance"]["passing_countries"]
    )
    assert sorted(
        country_status["governance"]["passing_countries"]
        + country_status["governance"]["benchmark_only_countries"]
    ) == sorted(country_status["eligible_countries"])
    assert set(country_backtest["country_code"]) == set(
        country_status["eligible_countries"]
    )
    assert pd.to_datetime(country_backtest["target_release_date"]).gt(
        pd.to_datetime(country_backtest["information_date"])
    ).all()
    country_attributions = [
        column for column in country_forecasts if column.startswith("attr_")
    ]
    assert country_forecasts[country_attributions].sum(axis=1).to_numpy() == pytest.approx(
        country_forecasts["prediction"].to_numpy()
    )
    assert sum(item["candidate_mae_win"] for item in country_status["comparisons"]) == (
        country_status["governance"]["passing_count"]
    )


def test_dashboard_export_schema_and_migration_flag():
    raw = (ROOT / "json" / "decomposition_export.json").read_text()
    assert "NaN" not in raw
    assert "Infinity" not in raw
    bundle = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert bundle["schema_version"] == "2.0"
    assert bundle["publication_status"] == "research_candidate"
    assert bundle["benchmark_comparison"]["qualifying_champion"] is None
    assert bundle["chart_start"] == "2021-01"
    assert bundle["target_metadata"]["series_id"] == "S001XGPP@G10"
    assert bundle["target_metadata"]["source"] == "Haver"
    assert bundle["attribution_metadata"]
    for metadata in bundle["attribution_metadata"].values():
        assert metadata["description"]
        assert metadata["source"]
        assert metadata["provider_series_id"]
    assert bundle["records"]
    for row in bundle["records"]:
        assert row["estimate_type"] in {"forecast", "nowcast_partial", "nowcast_complete", "backcast"}
        assert row["is_forecast"] == (row["actual"] is None)


def test_checked_in_user_interfaces_use_governed_language():
    dashboard = (ROOT / "html" / "dashboard.html").read_text()
    jsx = (ROOT / "jsx" / "global_gdp_nowcast.jsx").read_text()
    for text in [dashboard, jsx]:
        assert "global-only" not in text.lower()
        assert "winner:" not in text.lower()
        assert "driver decomposition" not in text.lower()
        assert "single-factor dfm" not in text.lower()
    assert "research candidate" not in dashboard.lower()
    assert "illustrative economic research" in dashboard.lower()
    assert "research candidate" in jsx.lower()
    assert "members:['japan','other_advanced']" in dashboard
    assert "Other advanced economies incl. Japan" in dashboard
    assert "Activity and trade" in dashboard
    assert "Surveys and confidence" in dashboard
    assert "Financial markets and conditions" in dashboard


def test_trade_ip_smoothing_remains_a_governed_sensitivity():
    sensitivity = json.loads(
        (ROOT / "json" / "trade_ip_smoothing_sensitivity.json").read_text()
    )
    assert sensitivity["source_series_are_already_seasonally_adjusted"] is True
    assert sensitivity["governance"]["production_panel_changed"] is False
    assert sensitivity["governance"]["display_model_changed"] is False
    comparison = sensitivity["paired_comparison"]["trailing_2m_mean"]
    assert comparison["relative_mae_change_percent"] < 0
    lower, upper = comparison["squared_loss_block_bootstrap"][
        "confidence_interval_95"
    ]
    assert lower < 0 < upper


def test_exporter_fails_closed_contract_is_present():
    source = (ROOT / "py" / "05_export.py").read_text()
    assert "publication blocked" in source
    assert "defaulting" not in source


def test_dashboard_contains_provenance_table_and_attribution_history_chart():
    dashboard = (ROOT / "html" / "dashboard.html").read_text()
    assert "Global data and contribution breakdown" in dashboard
    assert "Quarterly global GDP" in dashboard
    assert "Top-down decomposition" in dashboard
    assert "Bottom-up decomposition" in dashboard
    assert 'id="stack-chart"' in dashboard
    assert dashboard.index("Bottom-up decomposition") < dashboard.index(
        "Top-down decomposition"
    )
    assert dashboard.index("Methodology in brief") < dashboard.index(
        "Technical methodology"
    ) < dashboard.index("Global data and contribution breakdown")
    assert "Global growth outlook: two complementary estimates" in dashboard
    assert "Published global GDP growth, top-down nowcast, and regional purchasing-power-parity nowcast" in dashboard
    assert '<path class="bottomup"' in dashboard
    assert '<path class="interval"' not in dashboard
    assert 'id="regional-chart"' not in dashboard
    assert 'id="regional-comparison"' not in dashboard
    assert 'id="regional-stack-chart"' in dashboard
    assert 'id="regional-stack-legend"' in dashboard
    assert "topDownPalette" in dashboard
    assert "regionalPalette" in dashboard
    assert "2021 Q1" in dashboard
    assert "Global overview" in dashboard
    assert "Countries &amp; regions" in dashboard
    assert "Global indicators" in dashboard
    assert 'data-tab-target="indicators"' in dashboard
    assert 'id="indicator-grid"' in dashboard
    assert '"indicator_history":[' in dashboard
    assert "Data &amp; methodology" in dashboard
    assert "Publication gate" not in dashboard
    assert "Validation &amp; governance" not in dashboard
    assert "Regional activity challenger" not in dashboard
    assert "Provider-attested completion audit" not in dashboard
    assert 'id="geo-select"' not in dashboard
    assert 'id="geo-tabs"' in dashboard
    assert 'class="geo-tab"' in dashboard
    assert 'id="geo-growth-chart"' in dashboard
    assert 'class="estimate-bridge"' in dashboard
    assert 'id="geo-attr-chart"' in dashboard
    assert "GDP measure and economic signals" in dashboard
    assert "GDP measure or regressor" in dashboard
    assert "Source and coverage" in dashboard
    assert "AR(1) persistence baseline" in dashboard
    assert "Economic assessment" in dashboard
    assert 'id="economic-analysis"' in dashboard
    assert "these country comparisons are diagnostics rather than PPP contribution weights" not in dashboard
    assert "These contributions describe the model's forecast arithmetic, not a causal decomposition of GDP" not in dashboard
    assert "Compared with the prior quarter" in dashboard
    assert "twoQuartersBack" in dashboard
    assert "Additional country views" in dashboard
    assert "const cards=[['Last published global GDP'" in dashboard
    assert "],['Top-down estimate'" in dashboard
    assert "],['Regional PPP estimate'" in dashboard
    for country in [
        "Australia", "Brazil", "Canada", "United Kingdom", "Indonesia",
        "South Korea", "Mexico", "Türkiye", "South Africa", "Switzerland",
        "Chile", "Czechia", "Denmark", "Hungary", "Israel", "Norway",
        "Poland", "Sweden",
    ]:
        assert country in dashboard
    assert "Initially published GDP" in dashboard
    for indicator in [
        "Trade volumes", "Industrial production", "OECD CLI (separate proxy)",
        "Oil price signal", "Semiconductor equity expectations", "Copper (Dr. Copper)",
        "Yield curve (10y-2y)", "USD index (easing = +)", "VIX (calm = +)",
        "Equity market performance", "EM / sovereign spread proxy", "Retail sales",
        "Consumer confidence", "Business confidence",
        "COVID stringency (less strict = +)",
    ]:
        assert indicator in dashboard


def test_dashboard_is_a_single_self_contained_html_file():
    dashboard = (ROOT / "html" / "dashboard.html").read_text()

    class ExternalReferenceFinder(HTMLParser):
        def __init__(self):
            super().__init__()
            self.references = []

        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in {"src", "href", "data", "poster"} and value:
                    self.references.append((tag, key, value))

    finder = ExternalReferenceFinder()
    finder.feed(dashboard)
    assert finder.references == []
    assert dashboard.count("<style>") == 1
    assert dashboard.count("<script>") == 1
    assert "url(" not in dashboard.lower()
    assert "fetch(" not in dashboard
    assert "XMLHttpRequest" not in dashboard
    assert "file://" not in dashboard.lower()
    assert "/Volumes/" not in dashboard
    assert "const bundle={" in dashboard
    assert ",regional={" in dashboard
    for placeholder in ["__BUNDLE__", "__SUMMARY__", "__REGISTRY__", "__REGIONAL__"]:
        assert placeholder not in dashboard
