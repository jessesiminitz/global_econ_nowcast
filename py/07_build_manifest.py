"""Create and verify the deterministic run/provenance manifest."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import pandas as pd

from data_contracts import file_sha256
from paths import CSV, JSON, ROOT


INPUTS = [
    CSV / "panel_monthly.csv",
    CSV / "gdp_quarterly.csv",
    JSON / "series_catalog.json",
    JSON / "target_metadata.json",
    JSON / "asof_data_manifest.json",
    JSON / "run_config.json",
    JSON / "regional_catalog.json",
    JSON / "regional_financial_conditions_catalog.json",
    JSON / "regional_vintage_catalog.json",
    JSON / "regional_first_release_snapshot.json",
    JSON / "residual_vintage_catalog.json",
    JSON / "residual_first_release_snapshot.json",
    JSON / "residual_ppp_snapshot.json",
    JSON / "economic_data_mcp_audit.json",
]
ARTIFACTS = [
    CSV / "backtest_report.csv",
    CSV / "quarterly_decomposition_static_pca.csv",
    CSV / "quarterly_decomposition_elastic_net.csv",
    CSV / "dynamic_factor_forecasts.csv",
    JSON / "backtest_summary.json",
    JSON / "model_registry.json",
    JSON / "decomposition_export.json",
    JSON / "dynamic_factor_news.json",
    CSV / "regional_gdp_growth.csv",
    CSV / "regional_ppp_weights_annual.csv",
    CSV / "regional_ppp_weights.csv",
    CSV / "regional_benchmark_forecasts.csv",
    CSV / "regional_bottom_up_forecasts.csv",
    CSV / "regional_comparison.csv",
    CSV / "regional_indicator_panel.csv",
    CSV / "regional_cli_bridge_forecasts.csv",
    CSV / "regional_cli_bottom_up_forecasts.csv",
    CSV / "regional_candidate_comparison.csv",
    CSV / "regional_backtest.csv",
    CSV / "regional_backtest_aggregate.csv",
    JSON / "regional_backtest_summary.json",
    CSV / "regional_activity_panel.csv",
    JSON / "regional_activity_panel_status.json",
    CSV / "regional_activity_backtest.csv",
    CSV / "regional_activity_backtest_aggregate.csv",
    JSON / "regional_activity_backtest_summary.json",
    CSV / "regional_activity_forecasts.csv",
    CSV / "regional_activity_bottom_up_forecasts.csv",
    CSV / "regional_activity_comparison.csv",
    CSV / "regional_financial_panel.csv",
    JSON / "regional_financial_panel_status.json",
    CSV / "regional_financial_backtest.csv",
    CSV / "regional_financial_backtest_aggregate.csv",
    JSON / "regional_financial_backtest_summary.json",
    CSV / "regional_credit_market_panel.csv",
    JSON / "regional_credit_market_panel_status.json",
    CSV / "regional_credit_market_backtest.csv",
    CSV / "regional_credit_market_backtest_aggregate.csv",
    JSON / "regional_credit_market_backtest_summary.json",
    CSV / "country_indicator_extension.csv",
    JSON / "country_indicator_extension_status.json",
    CSV / "country_activity_backtest.csv",
    CSV / "country_activity_forecasts.csv",
    JSON / "country_activity_status.json",
    JSON / "provider_attestation_status.json",
    CSV / "trade_ip_smoothing_sensitivity.csv",
    JSON / "trade_ip_smoothing_sensitivity.json",
    CSV / "regional_shadow_forecasts.csv",
    CSV / "regional_shadow_scores.csv",
    JSON / "regional_shadow_status.json",
    CSV / "regional_gdp_first_release.csv",
    CSV / "regional_activity_backtest_first_release.csv",
    JSON / "regional_gdp_vintage_status.json",
    JSON / "regional_first_release_backtest_summary.json",
    CSV / "residual_country_gdp_first_release.csv",
    CSV / "residual_country_ppp_weights.csv",
    CSV / "residual_group_first_release_proxies.csv",
    CSV / "residual_group_backtest_first_release.csv",
    JSON / "residual_vintage_status.json",
    JSON / "regional_model_status.json",
    ROOT / "html" / "dashboard.html",
    ROOT / "pdf" / "global_gdp_nowcast.pdf",
    ROOT / "png" / "validation_fit.png",
    ROOT / "png" / "validation_fit_2022.png",
    ROOT / "png" / "decomposition_static_pca.png",
    ROOT / "png" / "decomposition_static_pca_2022.png",
    ROOT / "png" / "decomposition_elastic_net_raw.png",
    ROOT / "png" / "decomposition_elastic_net_raw_2022.png",
]


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _git_state() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary"], cwd=ROOT)
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT)
        return {
            "commit": commit,
            "dirty": bool(diff or untracked),
            "working_tree_sha256": hashlib.sha256(diff + untracked).hexdigest(),
        }
    except Exception:
        return {"commit": "unknown", "dirty": True, "working_tree_sha256": "unknown"}


def _versions() -> dict:
    names = ["numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "matplotlib"]
    return {name: importlib.metadata.version(name) for name in names}


def build_manifest() -> dict:
    missing = [_relative(path) for path in INPUTS + ARTIFACTS if not path.exists()]
    if missing:
        raise RuntimeError(f"publication blocked: required artifacts missing: {missing}")
    with (JSON / "model_registry.json").open() as handle:
        registry = json.load(handle)
    with (JSON / "target_metadata.json").open() as handle:
        target = json.load(handle)
    with (JSON / "decomposition_export.json").open() as handle:
        export = json.load(handle)
    with (JSON / "regional_shadow_status.json").open() as handle:
        regional_shadow = json.load(handle)
    with (JSON / "regional_gdp_vintage_status.json").open() as handle:
        regional_vintage = json.load(handle)
    with (JSON / "residual_vintage_status.json").open() as handle:
        residual_vintage = json.load(handle)
    with (JSON / "provider_attestation_status.json").open() as handle:
        provider_attestation = json.load(handle)
    input_hashes = {_relative(path): file_sha256(path) for path in INPUTS}
    artifact_hashes = {_relative(path): file_sha256(path) for path in ARTIFACTS}
    identity_payload = json.dumps(
        {"inputs": input_hashes, "models": registry["models"], "information_date": export["information_date"]},
        sort_keys=True,
    ).encode()
    panel_columns = [
        column
        for column in pd.read_csv(CSV / "panel_monthly.csv", nrows=0).columns
        if not column.startswith("Unnamed:")
    ]
    manifest = {
        "schema_version": "2.0",
        "run_id": hashlib.sha256(identity_payload).hexdigest()[:20],
        "information_date": export["information_date"],
        "evidence_status": "development_only",
        "publication_status": export["publication_status"],
        "git": _git_state(),
        "environment": _versions(),
        "inputs": input_hashes,
        "artifacts": artifact_hashes,
        "target_definition": target,
        "panel_columns": panel_columns,
        "model_registry": registry,
        "source_composition_verified": False,
        "provider_attestation_verified": True,
        "provider_attestation": {
            "connector": provider_attestation["connector"],
            "target_attestation": provider_attestation["target_attestation"],
            "indicator_attestation": provider_attestation["indicator_attestation"],
        },
        "publication_blockers": [
            "archived first-release world GDP target vintages are unavailable",
            "indicator histories use release-lag reconstruction",
            "top-down fallback provider choices predate per-fetch source attestation",
            "regional bottom-up histories use derived residual targets and latest-vintage PPP weights",
            regional_shadow["publication_blocker"],
            regional_vintage["remaining_blocker"],
            residual_vintage["publication_blockers"][1],
        ],
    }
    path = JSON / "run_manifest.json"
    with path.open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def verify_manifest(manifest: dict) -> None:
    for relative, expected in {**manifest["inputs"], **manifest["artifacts"]}.items():
        actual = file_sha256(ROOT / relative)
        if actual != expected:
            raise RuntimeError(f"manifest checksum mismatch: {relative}")


if __name__ == "__main__":
    output = build_manifest()
    verify_manifest(output)
    print(json.dumps({"run_id": output["run_id"], "verified": True, "publication_blockers": output["publication_blockers"]}, indent=2))
