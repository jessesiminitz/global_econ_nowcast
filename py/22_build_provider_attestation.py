"""Build a deterministic provider/vintage attestation from governed artifacts."""
from __future__ import annotations

import json

import pandas as pd

from data_contracts import file_sha256
from paths import CSV, JSON


OUTPUT_PATH = JSON / "provider_attestation_status.json"


def main() -> None:
    mcp_audit_path = JSON / "economic_data_mcp_audit.json"
    regional_vintage_path = JSON / "regional_gdp_vintage_status.json"
    residual_path = JSON / "residual_vintage_status.json"
    activity_path = JSON / "regional_activity_panel_status.json"
    policy_path = JSON / "regional_financial_panel_status.json"
    market_path = JSON / "regional_credit_market_panel_status.json"
    shadow_path = JSON / "regional_shadow_status.json"
    audit = json.loads(mcp_audit_path.read_text())
    regional = json.loads(regional_vintage_path.read_text())
    residual = json.loads(residual_path.read_text())
    activity = json.loads(activity_path.read_text())
    policy = json.loads(policy_path.read_text())
    market = json.loads(market_path.read_text())
    shadow = json.loads(shadow_path.read_text())
    run_config = json.loads((JSON / "run_config.json").read_text())
    country_targets = pd.read_csv(CSV / "residual_country_gdp_first_release.csv")
    output = {
        "schema_version": "1.0",
        "information_date": run_config["information_date"],
        "target_vintage_audit_information_date": regional["information_date"],
        "connector": audit["connector"],
        "target_attestation": {
            "regional_true_vintage_rows": regional["observation_count"],
            "regional_covered_regions": regional["covered_regions"],
            "country_true_vintage_rows": int(len(country_targets)),
            "country_count": int(country_targets["country_code"].nunique()),
            "release_date_quality": "provider_attested_ALFRED_initial_release",
        },
        "indicator_attestation": {
            "regional_activity": {
                "row_count": activity["row_count"],
                "sources": activity.get("sources", [activity["source"]]),
                "release_date_quality": activity["vintage_quality"],
                "provider_release_dates_available": False,
                "china": activity["coverage"]["china"],
            },
            "bis_policy_rate": {
                "row_count": policy["row_count"],
                "release_date_quality": policy["vintage_quality"],
                "provider_release_dates_available": False,
            },
            "fred_credit_market": {
                "row_count": market["row_count"],
                "release_date_quality": market["vintage_quality"],
                "provider_release_dates_available": True,
            },
        },
        "coverage_attestation": {
            "china": audit["china_quarterly_gdp"],
            "other_emerging": audit["coverage_conclusion"],
            "seven_region_first_release_aggregate_available": False,
        },
        "prospective_attestation": {
            "state": shadow["state"],
            "completed_complete_quarters": shadow["completed_complete_quarters"],
            "required_complete_quarters": shadow["required_complete_quarters"],
            "validated": shadow["validated"],
            "calendar_bound": shadow["calendar_bound"],
            "minimum_completion_target_quarter": shadow[
                "minimum_completion_target_quarter"
            ],
        },
        "unresolved_external_constraints": [
            "No compatible China quarterly ALFRED series exists in the connected catalog.",
            "Verified other-emerging first-release coverage remains below 80% PPP.",
            "OECD/Haver activity and BIS policy-rate histories expose no observation-level release dates.",
            "The prospective cohort requires future releases and is incomplete by construction."
        ],
        "input_sha256": {
            path.name: file_sha256(path)
            for path in [
                mcp_audit_path, regional_vintage_path, residual_path, activity_path,
                policy_path, market_path, shadow_path,
            ]
        },
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
