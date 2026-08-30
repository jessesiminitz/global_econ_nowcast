# Global GDP Nowcast — Consolidated Handoff

*Consolidates `README.md`, `CLAUDE.md`, and `ECONOMIC_METHODOLOGY_REVIEW.md` (review dated 2026-08-21). Last updated 2026-08-30.*

## Bottom line

This is a governed **research** system that estimates PPP-weighted world real GDP growth from a monthly global-activity panel. It is not a validated real-time forecasting product, and by its own rules cannot become one until eight frozen prospective first-release quarters complete (earliest 2028 Q2). The 2026-08-21 methodology audit drove a substantial rebuild: the as-of/vintage data layer, matched-origin evaluation, fail-closed target, model registry, renamed static bridge plus a genuine mixed-frequency DFM, and a no-champion publication gate are all now in place. The P0-5 elastic-net fixes have been verified in code and locked with regression tests. The remaining gates are now **data- and calendar-bound only** — true first-release vintages for China and most EM, and the prospective shadow cohort — not open code work.

## Latest run (information_date 2026-08-30)

The operational `information_date` in `run_config.json` was advanced from 2026-08-21 to **2026-08-30** and the full pipeline re-ran end-to-end (all 39 tests pass). This is how the system moves forward: each run advances the information date, the as-of store exposes newly released observations, and the append-only shadow ledger is extended without rewriting prior frozen forecasts.

- **Top-down nowcast:** 2026 Q2 **3.6%** SAAR (complete nowcast, 98% coverage); 2026 Q3 3.7% (partial, 24%); 2026 Q4 3.8% / 2027 Q1 3.7% (forecast). Last published world GDP: 2026 Q1 **3.0%**. Regional PPP estimate for 2026 Q2: **3.1%**. Status remains `research_candidate`.
- **Shadow ledger preserved:** the 9 prospective rows frozen on 2026-08-21 were kept intact — advancing the date did not create a new first forecast for those already-frozen target quarters, so immutability held.
- **Data provenance caveat:** the raw refresh ran with Haver *not* engaged (the run used FRED/OECD/CPB/yfinance/IMF fallbacks). It is a valid governed run but not Haver-primary/true-vintage for the top-down panel; re-run stage 01 with `HAVER_API_KEY` exported for the authoritative source.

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

| Model ID | What it is | Registry state |
|---|---|---|
| `static_pca_bridge_v1` | Ridge-regularized static PCA bridge benchmark (Kalman factor is diagnostic only) | shadow |
| `elastic_net_raw_v2` | Raw quarterly indicators, fold-local imputation/scaling, time-series parameter selection | development |
| `dynamic_factor_mq_v1` | Genuine mixed-frequency state-space `DynamicFactorMQ`, ragged edge + news effects | development |
| `regional_ppp_aggregate_v1` | Seven-block bottom-up PPP benchmark (target-only AR(1)) | development |

Regional challengers live in the regional-stage artifacts, not the top-level registry. `regional_cli_ip_retail_shrunk_v2` is the **selected development regional forecast** (passed the post-2020 matched-origin gate; supplies the dashboard's orange segment). Rejected challengers: `regional_cli_bridge_v1` (unshrunk CLI), a policy-rate financial add, and a Baa-spread/VIX credit-market add. The blue top-down nowcast is unchanged by any regional work.

## Pipeline and commands

Use the repo venv; set a writable cache if the host cache is restricted.

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
PYTHONPYCACHEPREFIX=/tmp/nowcast_pycache .venv/bin/python -m pytest -q tests
```

Full run order (see `README` history for per-script notes):
`01_build_panel_real` → `01b_build_asof_store` → `02_estimate_static_pca` → `03_estimate_ml` → `04_backtest` → `06_estimate_dynamic_factor` → `05_export` → `09`–`22` regional/country/attestation stages → `08_build_dashboard --pdf` → `07_build_manifest` → `pytest`. `05_export` runs after `06` intentionally (export needs the DFM); do not "fix" the numeric order.

Preconditions in one place:
- `01_build_panel_real.py` is the **only** networked stage; it requires `HAVER_API_KEY`. FRED/ALFRED (the economic-data connector) supplies the only true vintages currently available.
- `.env` (git-ignored) may hold Haver/FRED keys; fallback creds are documented in `py/haver_client.py`.
- Set `NOWCAST_INFORMATION_DATE=YYYY-MM-DD` for a historical or frozen operational run.

## Architecture

- `data_contracts.py` — Observation/Forecast schemas, target validation, estimate types, SQLite as-of queries.
- `model_lib.py` — static PCA benchmark, fold-safe raw elastic net, mixed-frequency state-space candidate, affine quarter forecasting, intervals, migration alias.
- `04_backtest.py` — monthly matched origins, benchmarks, bootstrap comparisons, research-candidate selection, no-champion gate.
- `05_export.py` — requires both evaluation and registry artifacts; never defaults to a model.
- `08_build_dashboard.py` — generates the checked-in HTML/PDF from the versioned JSON bundle; never hand-edit generated HTML.
- `07_build_manifest.py` — records and verifies deterministic checksums.

## Data, target, and evaluation rules

- Every observation carries reference/release/vintage dates plus source, unit, seasonal adjustment, transform, status, and vintage quality. As-of queries enforce `release_date <= information_date` and take only the latest vintage available by that date.
- Missing observations remain missing — no blanket interpolation.
- The production target must be quarterly, seasonally adjusted, real, world, PPP-weighted. If Haver and the explicit IMF quarterly series are unavailable, the refresh **fails**; annual World Bank growth is context only.
- Evaluation reconstructs monthly origins from six months before each target quarter through pre-release, reporting forecast / partial-nowcast / complete-nowcast / later-vintage backcast cohorts separately against expanding-mean, trailing-mean, AR(1), and PMI/IP bridge benchmarks. First-release GDP is the primary scoring target; because it is not fully loaded, the checked-in report is explicitly a latest-revised sensitivity exercise and can name a research display model but not a champion.

## Publication gate

Publication stays blocked until: as-of integrity and target provenance pass; the candidate beats the best matched-origin naive benchmark with paired block-bootstrap uncertainty; interval coverage is reported; **eight frozen prospective first releases complete**; and all source-composition and reproducibility checks pass. Until then all user-facing output reads "research candidate."

## Methodology-audit status (2026-08-21 review → current)

| # | Audit finding (priority) | Current status |
|---|---|---|
| P0-1 | Backtest not real-time / no vintages | **Addressed** — as-of store + matched-origin harness; caveat: mostly reconstructed release lags, true ALFRED vintages only for US/India/Japan + EA proxy |
| P0-2 | Same record reused for selection | **Open by construction** — registry + frozen shadow gate built, but no untouched final test until the 8-quarter cohort completes (≥2028 Q2) |
| P0-3 | Target can silently change concept | **Addressed** — fail-closed target; annual WB growth demoted to context |
| P0-4 | "DFM" was a static PCA bridge | **Addressed** — bridge renamed; genuine `DynamicFactorMQ` added |
| P0-5 | Elastic-net intercept/leakage/redundant features | **Verified + tested** — `elastic_net_raw_v2` uses raw features only (no PCA duplication), fold-local preprocessing, and a learned intercept; regression tests lock genuine fold-local scaling and no hidden trend-window dependence |
| P1-6 | Missing benchmarks/intervals/comparison | **Addressed** — four naive benchmarks, bootstrap uncertainty, intervals |
| P1-7 | Horizons conflated | **Addressed** — explicit estimate types + information date/coverage |
| P1-8 | Geography ≠ global target | **Addressed (development)** — regional bottom-up program with PPP weights |
| P1-9 | Look-ahead / discarded missing data | **Addressed** — missing stays missing; release-aware |
| P1-10 | Fragile stress-regime winner rule | **Addressed** — replaced by no-champion governance gate |
| P2-11 | Loose transforms/labels | **Partially addressed** — concept changes now get distinct IDs; per-series lag/label discipline ongoing |
| P2-12 | Decomposition treated as causal | **Addressed** — labeled predictive attribution |
| P2-13 | Weak reproducibility/provenance | **Addressed** — run manifest, checksums, provider attestation |

## Known blockers and open items

1. **First-release vintage coverage is the binding constraint.** China has no compatible provider-native quarterly real-GDP vintage; verified non-OECD emerging coverage is ~17.7% of its 2024 PPP block; Russia/Argentina/Saudi lack pre-2021 SA initial-release history. No mixed-quality seven-region first-release aggregate is emitted. Frozen in `json/economic_data_mcp_audit.json`.
2. **Prospective shadow cohort is calendar-bound.** Begins 2026 Q3; earliest eighth target 2028 Q2. Production validation cannot precede those releases.

*Resolved 2026-08-30: the P0-5 elastic-net fixes were verified against `model_lib.py` and locked with two regression tests; the misleadingly named `py/02_estimate_dfm.py` migration shim (which ran the static PCA estimator) was removed, leaving `06_estimate_dynamic_factor.py` as the single dynamic-factor entry point.*

## Recommendations

Status as of 2026-08-30: the four code/documentation actions below are **applied**; the two standing items are prioritization and labeling guidance with no code to change.

1. ~~**Confirm, then close, the P0-5 fixes in code.**~~ **Done.** Verified in `model_lib.py`: `fit_elastic_net` uses raw indicators only (no raw-plus-PCA duplication), fits all learned transforms inside each `TimeSeriesSplit` fold, and learns its intercept directly (the cancelling trailing-trend correction was removed). Locked with `test_elastic_preprocessing_is_genuinely_fold_local` (fold scaler means must differ from the full-sample mean) and `test_trend_window_does_not_leak_into_elastic_net` (changing `TREND_WINDOW_QUARTERS` must not move predictions).
2. **Treat vintage coverage, not modeling, as the critical path.** Every remaining publication blocker traces to first-release data availability. Effort spent tuning factors or penalties will not move the gate; effort spent sourcing archived first-release vintages for China and most EM will. Prioritize accordingly.
3. ~~**Retire the source files this document replaces.**~~ **Done.** `CLAUDE.md` is now a thin pointer to this handoff (retaining the invariants inline, since it loads first); `ECONOMIC_METHODOLOGY_REVIEW.md` is archived at `archive/ECONOMIC_METHODOLOGY_REVIEW_2026-08-21.md` with a header marking it superseded.
4. ~~**Resolve the duplicate DFM script.**~~ **Done.** Removed `py/02_estimate_dfm.py` (a completed migration shim that ran the static PCA estimator under a DFM name); `06_estimate_dynamic_factor.py` is the single dynamic-factor entry point.
5. **Hold the "research candidate" label without exception** until the calendar-bound cohort completes. The governance is sound; the main risk now is an internal or external reader treating the latest-revised sensitivity report as evidence of real-time accuracy.
