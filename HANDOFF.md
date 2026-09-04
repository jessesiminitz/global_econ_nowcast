# Global GDP Nowcast — Consolidated Handoff

*Consolidates README, CLAUDE.md, and the 2026-08-21 methodology review (archived under `archive/`). Last updated 2026-09-04.*

## Bottom line

Governed **research** system estimating PPP-weighted world real GDP growth from a monthly global-activity panel. Not a validated real-time product, and cannot be until eight frozen prospective first-release quarters complete (earliest 2028 Q2). The 2026-08-21 audit drove a rebuild — as-of/vintage layer, matched-origin evaluation, fail-closed target, model registry, renamed static bridge plus a genuine mixed-frequency DFM, and a no-champion gate — all in place, with the P0-5 elastic-net fixes verified and locked by tests. Remaining gates are **data- and calendar-bound only** (first-release vintages for China/most EM; the shadow cohort), not open code work.

## Latest run (information_date 2026-09-03)

Full pipeline re-ran end-to-end after advancing `run_config.json` from 2026-08-21 (41 tests pass). Each run advances the information date; the as-of store exposes newly released data and the append-only shadow ledger extends without rewriting prior frozen forecasts.

- **Top-down nowcast:** 2026 Q2 **3.63%** SAAR (complete, 98% coverage); Q3 **3.54%** (partial); Q4 **3.63%** / 2027 Q1 **3.61%** (forecast). Last published GDP 2026 Q1 **3.03%**. Status `research_candidate`.
- **Shadow ledger:** the 9 rows frozen 2026-08-21 stayed intact (advancing the date created no new first forecast for those quarters).
- **Provenance:** the global refresh used Haver-primary inputs. The regional activity panel now adds China industrial production (`H924D@EMERGE`) and an explicitly labeled real-retail proxy (`H924TRS/H924PC@EMERGE`); both are current through July 2026 and release-gated through June 2026. Haver does not expose observation-level release dates for these series, so this remains a latest-vintage/reconstructed-lag research run rather than a true-vintage run.
- **Dashboard (Global overview):** the top-down decomposition now sums to the estimate via a baseline-pace component and displays broader economic categories; the underlying series-level contributions are unchanged. The bottom-up chart groups Japan with other advanced economies for legibility while retaining the seven-region data. The outlook line chart shades the forecast period.
- **Trade/IP smoothing sensitivity:** both Haver/CPB source indexes are already SA. A causal two-month mean lowers month-to-month signal volatility about 25% and matched-origin MAE 0.77%, but the paired block-bootstrap interval crosses zero; it remains a separately identified sensitivity and does not change the production panel, display model, or frozen forecasts.

## Non-negotiable invariants

Never:
- Describe `static_pca_bridge_v1` as a dynamic factor model.
- Use annual-to-quarterly GDP interpolation as the quarterly target.
- Expose an observation with `release_date > information_date`.
- Silently substitute a different economic concept under the same feature or model ID.
- Fit preprocessing on a time-series validation period.
- Call predictive attribution causal or a national-accounts contribution.
- Emit a "winner" when `model_registry.json` has no qualifying champion.
- Default the exporter to a model when evaluation artifacts are missing.

## Models and registry states

| Model ID | What it is | State |
|---|---|---|
| `static_pca_bridge_v1` | Ridge-regularized static PCA bridge benchmark (Kalman factor diagnostic only) | shadow |
| `elastic_net_raw_v2` | Raw quarterly indicators, fold-local imputation/scaling, TS parameter selection | development |
| `dynamic_factor_mq_v1` | Genuine mixed-frequency state-space `DynamicFactorMQ`, ragged edge + news | development |
| `regional_ppp_aggregate_v1` | Seven-block bottom-up PPP benchmark (target-only AR(1)) | development |

Regional challengers live in the regional-stage artifacts, not the registry. `regional_cli_ip_retail_shrunk_v2` is the **selected development regional forecast** (passed the post-2020 matched-origin gate; the dashboard's orange segment). Rejected: `regional_cli_bridge_v1` (unshrunk CLI), a policy-rate financial add, a Baa-spread/VIX credit-market add. The blue top-down nowcast is unchanged by regional work.

## Pipeline, commands, preconditions

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
PYTHONPYCACHEPREFIX=/tmp/nowcast_pycache .venv/bin/python -m pytest -q tests
```

Run order: `01_build_panel_real` → `01b_build_asof_store` → `02_estimate_static_pca` → `03_estimate_ml` → `04_backtest` → `06_estimate_dynamic_factor` → `05_export` → `09`–`22` (regional/country/attestation) → `23_evaluate_trade_ip_smoothing` → `08_build_dashboard --pdf` → `07_build_manifest` → `pytest`. `05_export` after `06` is intentional (export needs the DFM); don't "fix" the numeric order. Stage 23 is a sensitivity only and must not overwrite the production panel or display model.

- `01_build_panel_real.py` and `11_build_regional_activity_panel.py` are networked stages. Stage 01 needs `HAVER_API_KEY` for Haver-primary inputs (else governed FRED/OECD/CPB/yfinance/IMF fallbacks); stage 11 uses fail-closed Haver EMERGE overrides for China IP and CPI-deflated retail activity alongside OECD member data. FRED/ALFRED supplies the only true vintages currently available.
- `.env` (git-ignored) holds Haver/FRED keys. The direct Haver client auto-loads it; export any additional provider keys required by other stages in the shell before running.
- Set `NOWCAST_INFORMATION_DATE=YYYY-MM-DD` for a historical/frozen run (or edit `run_config.json` to advance the operational date).

## Architecture

- `data_contracts.py` — schemas, target validation, estimate types, SQLite as-of queries.
- `model_lib.py` — static PCA benchmark, fold-safe raw elastic net, mixed-frequency state-space candidate, affine forecasting, intervals.
- `04_backtest.py` — matched origins, benchmarks, bootstrap comparisons, research-candidate selection, no-champion gate.
- `05_export.py` — requires evaluation + registry artifacts; never defaults to a model. `08_build_dashboard.py` builds the checked-in HTML/PDF from the versioned JSON bundle via `dashboard_template.html` (never hand-edit generated HTML). `07_build_manifest.py` records/verifies deterministic checksums.

## Data, target, evaluation rules

- Every observation carries reference/release/vintage dates + source, unit, seasonal adjustment, transform, status, vintage quality. As-of queries enforce `release_date <= information_date` and take the latest vintage available by that date. Missing observations stay missing — no blanket interpolation.
- The production target must be quarterly, SA, real, world, PPP-weighted. If Haver and the explicit IMF quarterly series are unavailable the refresh **fails**; annual World Bank growth is context only.
- Evaluation reconstructs monthly origins and reports forecast / partial-nowcast / complete-nowcast / backcast cohorts separately against expanding-mean, trailing-mean, AR(1), and PMI/IP bridge benchmarks. First-release GDP is the primary target; because it is not fully loaded, the checked-in report is a latest-revised sensitivity exercise — it can name a research display model but not a champion.

## Publication gate

Blocked until: as-of integrity and target provenance pass; the candidate beats the best matched-origin naive benchmark with paired block-bootstrap uncertainty; interval coverage is reported; **eight frozen prospective first releases complete**; and all source-composition and reproducibility checks pass. Until then all user-facing output reads "research candidate."

## Methodology-audit status (2026-08-21 review)

11 of 13 findings **addressed**. Exceptions/notes:
- **P0-2** (record reused for selection): **open by construction** — registry + frozen shadow gate exist, but there is no untouched final test until the 8-quarter cohort completes (≥2028 Q2).
- **P0-5** (elastic-net intercept/leakage/redundant features): **verified + tested** — raw features only (no PCA duplication), fold-local preprocessing, learned intercept; two regression tests lock genuine fold-local scaling and no hidden trend-window dependence.
- **P2-11** (transforms/labels): **partial** — concept changes get distinct IDs; per-series lag/label discipline ongoing.

## Known blockers

1. **First-release vintage coverage is binding.** China has no compatible quarterly real-GDP vintage; verified non-OECD EM ~17.7% of its 2024 PPP block; no seven-region first-release aggregate is emitted (frozen in `json/economic_data_mcp_audit.json`).
2. **Shadow cohort is calendar-bound.** Begins 2026 Q3; earliest eighth target 2028 Q2.

## Recommendations

Prior code/doc cleanups are complete (P0-5 verified + tested; docs consolidated here; the duplicate `02_estimate_dfm.py` shim removed — `06_estimate_dynamic_factor.py` is the sole DFM entry point). Standing:

1. **Vintage coverage is the critical path.** Publication blockers trace to first-release data availability, not modeling — prioritize sourcing archived first-release vintages for China and EM over tuning factors/penalties.
2. **Hold the "research candidate" label** until the cohort completes; the main risk is a reader treating the latest-revised sensitivity report as real-time accuracy.

## Restart after clearing context

- Read this file first, then confirm `git status` and `json/run_config.json`. The governed information date is 2026-09-03 even though this handoff was updated on 2026-09-04.
- Haver was authenticated and all September 3 Haver/OECD refreshes succeeded. China IP and retail coverage is complete in `regional_activity_panel_status.json`; July 2026 provider observations are conservatively release-gated through June 2026.
- The production top-down model still uses the existing SA three-month-annualized trade/IP signals. Smoothers are separate, non-selected sensitivities in `trade_ip_smoothing_sensitivity.json`; do not silently relabel or promote them.
- The immutable nine-row regional shadow ledger remains unchanged. No smoothing or China refresh rewrote a frozen forecast.
- The checked-in HTML and PDF are generated artifacts. Edit `html/dashboard_template.html`, then rebuild with `08_build_dashboard.py --pdf`; never hand-edit `html/dashboard.html`.
- Final verification for this state: manifest verified, 41 tests passed, and `git diff --check` passed.
