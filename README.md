# Global GDP research nowcast

This repository estimates PPP-weighted world real GDP growth from a monthly
global-activity panel. It is a governed **research system**, not yet a validated
real-time forecasting product. The current historical inputs are reconstructed
from latest histories and conservative release lags; archived first-release GDP
targets are not yet available.

## Model identities

- `static_pca_bridge_v1`: ridge-regularized static PCA bridge benchmark.
- `elastic_net_raw_v2`: raw quarterly indicators with fold-local imputation,
  scaling, and time-series parameter selection.
- `dynamic_factor_mq_v1`: genuine mixed-frequency state-space model using
  Statsmodels `DynamicFactorMQ`, including ragged-edge missing observations and
  predictive release-news effects.
- `regional_ppp_aggregate_v1`: seven-block bottom-up PPP benchmark using
  regional target-only AR(1) forecasts; development comparison only.
- `regional_cli_bridge_v1`: release-gated OECD composite-leading-indicator
  challenger; rejected after its matched-origin regional backtest.
- `regional_cli_ip_retail_shrunk_v2`: strongly shrunk regional CLI, industrial
  production, and retail bridge; selected development regional forecast after
  passing the post-2020 matched-origin gate. The top-down model is unchanged.

The static PCA bridge is not called a dynamic factor model. Predictive
attributions are algebraic model effects, not causal or national-accounts
contributions.

## Reproducible workflow

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python py/01_build_panel_real.py       # networked data refresh
.venv/bin/python py/01b_build_asof_store.py      # explicit release-gated store
.venv/bin/python py/02_estimate_static_pca.py    # benchmark
.venv/bin/python py/03_estimate_ml.py            # research candidate
.venv/bin/python py/04_backtest.py                # matched-origin evaluation
.venv/bin/python py/06_estimate_dynamic_factor.py
.venv/bin/python py/05_export.py
.venv/bin/python py/09_build_regional_data.py    # regional benchmark/comparison
.venv/bin/python py/10_backtest_regional.py      # matched-origin regional gate
.venv/bin/python py/11_build_regional_activity_panel.py
.venv/bin/python py/12_backtest_regional_activity.py
.venv/bin/python py/14_build_regional_vintage_targets.py
.venv/bin/python py/15_build_residual_vintage_proxies.py
.venv/bin/python py/16_build_regional_financial_panel.py
.venv/bin/python py/17_backtest_regional_financial.py
.venv/bin/python py/20_build_regional_credit_market_panel.py
.venv/bin/python py/21_backtest_regional_credit_market.py
.venv/bin/python py/19_build_country_indicator_extension.py
.venv/bin/python py/18_build_country_drilldowns.py
.venv/bin/python py/13_update_regional_shadow.py
.venv/bin/python py/22_build_provider_attestation.py
.venv/bin/python py/08_build_dashboard.py --pdf
.venv/bin/python py/07_build_manifest.py
.venv/bin/python -m pytest -q tests
```

Set `NOWCAST_INFORMATION_DATE=YYYY-MM-DD` when regenerating a historical or
frozen operational run. The networked refresh requires `HAVER_API_KEY`; fallback
credentials may be supplied through `.env` as documented in `py/haver_client.py`.

## Information-set and target rules

- Every observation carries reference, release, and vintage dates plus source,
  unit, seasonal-adjustment, transformation, status, and vintage quality.
- As-of queries enforce `release_date <= information_date` and select only the
  latest vintage available by that date.
- Missing observations remain missing. There is no blanket linear or centered
  interpolation.
- The production GDP target must be quarterly, seasonally adjusted, real,
  world, and PPP-weighted. If Haver and the explicit IMF quarterly series are
  unavailable, the refresh fails. Annual World Bank growth is context only.
- Concept-changing substitutes have separate series/model identities; CLI is
  not silently called PMI and EM equity returns are not silently called spreads.

## Evaluation and governance

The evaluation reconstructs monthly origins from six months before each target
quarter through the pre-release period. It reports forecast, partial-nowcast,
complete-nowcast, and later-vintage backcast cohorts separately, with expanding
mean, trailing mean, AR(1), and PMI/IP bridge benchmarks.

First-release GDP is the primary scoring target. Because it is not loaded yet,
the checked-in report is explicitly a latest-revised sensitivity exercise. It
may name a research display model but cannot name a qualifying champion.
Promotion also requires a frozen eight-quarter prospective shadow test,
beginning with the first unreleased quarter at the methodology freeze.

The current 2008–2026 record was used during earlier model development and can
never be relabeled as an untouched test. Its frozen checksums and limitations
are recorded under `archive/prototype_v1/`.

## Main artifacts

- `data/asof.sqlite` (generated, ignored): long-form release-gated observations.
- `json/series_catalog.json`: versioned provider, metadata, transform, lag, and
  geographic definitions.
- `csv/backtest_report.csv` / `json/backtest_summary.json`: matched-origin
  predictions, benchmarks, errors, intervals, and cohort metrics.
- `json/model_registry.json`: development/shadow/production states and gates.
- `json/decomposition_export.json`: versioned dashboard bundle with estimate
  types, intervals, coverage, information date, and target vintage.
- `json/dynamic_factor_news.json`: predictive effects of new releases.
- `json/regional_catalog.json`: regional GDP target definitions, compatibility
  flags, PPP components, and unresolved source blockers.
- `csv/regional_gdp_growth.csv` / `csv/regional_ppp_weights.csv`: governed
  regional target discovery data and exhaustive t-2 PPP weights.
- `csv/regional_benchmark_forecasts.csv` / `json/regional_model_status.json`:
  seven target-only regional AR(1) benchmarks and aggregation status.
- `csv/regional_bottom_up_forecasts.csv` / `csv/regional_comparison.csv`:
  PPP-aggregated regional estimates and matched top-down architecture gaps.
- `csv/regional_indicator_panel.csv` / `csv/regional_cli_bridge_forecasts.csv`:
  initial monthly regional CLI panel and release-gated bridge forecasts.
- `csv/regional_cli_bottom_up_forecasts.csv` /
  `csv/regional_candidate_comparison.csv`: PPP aggregate and side-by-side
  diagnostic for the unpromoted indicator challenger.
- `csv/regional_backtest.csv` / `csv/regional_backtest_aggregate.csv` /
  `json/regional_backtest_summary.json`: post-2020 matched-origin regional and
  PPP-aggregate CLI-versus-AR(1) errors, bootstrap uncertainty, and promotion
  decision.
- `csv/regional_activity_panel.csv` /
  `json/regional_activity_panel_status.json`: release-aware country CLI,
  industrial-production, and retail histories with explicit coverage gaps.
- `csv/regional_activity_backtest*.csv` /
  `json/regional_activity_backtest_summary.json`: nested shrinkage-candidate
  evaluation and matched-origin promotion result.
- `csv/regional_activity_forecasts.csv` /
  `csv/regional_activity_comparison.csv`: promoted development regional
  forecasts, PPP contributions, and unchanged top-down comparison.
- `csv/regional_shadow_forecasts.csv` / `csv/regional_shadow_scores.csv` /
  `json/regional_shadow_status.json`: append-only prospective forecasts,
  first-observed scores, and the eight-quarter regional confirmation gate.
- `json/regional_first_release_snapshot.json` /
  `json/regional_vintage_catalog.json`: frozen economic-data MCP responses and
  the provider-series/transform contract for regional first releases.
- `csv/regional_gdp_first_release.csv` /
  `csv/regional_activity_backtest_first_release.csv`: true ALFRED releases for
  the available regional blocks and a no-retuning sensitivity rescore.
- `json/residual_*_snapshot.json` / `json/residual_vintage_catalog.json`:
  frozen country GDP/PPP connector responses, classifications, and the 80%–105%
  residual-block reconciliation gate.
- `csv/residual_country_gdp_first_release.csv` /
  `csv/residual_group_first_release_proxies.csv` /
  `csv/residual_group_backtest_first_release.csv`: country vintages,
  coverage-audited regional proxies, and their frozen-model sensitivity scores.
- `json/run_manifest.json`: deterministic inputs, checksums, code/environment,
  target definition, blockers, and output provenance.
- `html/dashboard.html` / `pdf/global_gdp_nowcast.pdf`: reproducibly generated
  research dashboard.

The regional stage loads seven mutually exclusive target blocks and overlays a
bottom-up development benchmark on the dashboard's actual and top-down series.
The dashboard carries that PPP aggregate across the full post-2020 history and
shows a second stacked history in which each regional GDP growth rate is
multiplied by its time-varying PPP weight; the stacked bars reconcile to the
regional aggregate line.
China uses
OECD/NBS seasonally adjusted quarterly growth and India uses the current OECD
series mirrored by FRED. “Other advanced” and “other emerging” are explicit
PPP-weighted accounting residuals. Because those residual histories and the
t-2 PPP weights are latest-vintage reconstructions—and the regional models are
still target-only AR(1)s—the displayed comparison is diagnostic, not a
production model. A first OECD CLI bridge challenger is also emitted with a
45-day reconstructed release lag, but is not promoted into the dashboard line
until matched-origin evaluation shows that it improves on the AR(1) benchmark.
The initial unshrunk CLI bridge failed its 21-quarter evaluation. The subsequent
pre-specified shrinkage candidates correct that instability: the selected
CLI+industrial-production+retail specification lowers aggregate MAE, wins in
six of seven regions, and passes all five development promotion criteria. It
therefore supplies the orange forecast segment while the blue top-down nowcast
remains unchanged. Because selection and scoring use latest-vintage histories,
prospective confirmation is still required before production use. The current
regional shadow cohort freezes the first forecast for every target quarter
shared by the top-down model, selected regional model, and regional AR(1). A
score is appended only when all seven regional GDP blocks first become
available; neither the forecast nor that first pipeline-observed actual can be
rewritten. This is an operational prospective record, but it is not a substitute
for provider-attested archived first-release GDP vintages. The cohort begins in
2026 Q3; with eight consecutive targets, its earliest eighth target is 2028 Q2,
so production validation is explicitly calendar-bound until those releases arrive.

The economic-data connector now supplies true ALFRED first releases for the
United States, India, and Japan, plus a separately labeled EA19 proxy for the
EA20 dashboard block. The frozen regional model is rescored against those
targets without retuning: it improves on AR(1) for India and Japan, degrades for
the United States, and improves in the shorter euro-area proxy sample. China
and both residual blocks still lack a single provider-native regional release;
the country aggregation below resolves only the advanced-block sensitivity, so
the pipeline still refuses to construct a mixed-vintage global PPP score.

Country-level ALFRED discovery now covers 19 economies in the OECD residual.
Their combined World Bank PPP values reconcile to roughly 102% of the published
block—inside the frozen 80%–105% band—and the candidate improves on AR(1) by
7.4% in that first-release sensitivity. The verified non-OECD emerging set
covers only about 17.5% and the candidate underperforms AR(1) there by 15.9%.
Russia is excluded because its true-vintage quarterly series stops in 2021 Q3.
These country aggregates do not alter the displayed model or its frozen shadow
forecasts.

The next development block, regional financial conditions, has now completed
its first nested evaluation without changing the selected model. BIS monthly
central-bank policy rates cover all 14 planned country/area members. A
sign-flipped three-month policy-rate change, gated with a conservative 45-day
reconstructed lag, was added to the selected regional specification and scored
at the same 21 matched origins. It worsens PPP aggregate MAE by 4.0%, improves
only three of seven geographies, and fails the development gate; the selected
model and frozen shadow forecasts therefore remain unchanged. The U.S. NFCI is
verified as a supplemental full financial-conditions index. A separate global
credit/market challenger using the Moody's Baa spread and VIX is evaluated below;
these common proxies do not substitute for unavailable local regional indexes.

The dashboard also carries 18 development-only constituent-country drilldowns
for the residual blocks. In addition to Australia, Brazil, Canada, the United
Kingdom, Indonesia, South Korea, Mexico, Türkiye, and South Africa, the audited
extension adds Switzerland, Chile, Czechia, Denmark, Hungary, Israel, Norway,
Poland, and Sweden. Each uses its true ALFRED initial-release quarterly GDP
target and only the provider-native CLI, production, and retail series available
for that country. Matched-origin histories, current forecasts, exact predictive
attributions, and source details appear in the existing country/region selector.
Thirteen of 18 country candidates beat their AR(1) benchmark in the development
sample and are explicitly labeled as passing the development benchmark. Australia,
Switzerland, Chile, Denmark, and Sweden remain visible as benchmark-only models;
their AR(1) comparators are retained. Colombia is excluded for insufficient pre-2021 GDP history, Iceland for
stale activity inputs, and Costa Rica and New Zealand for unavailable compatible
OECD activity series. These models are explanatory drilldowns and never enter
the regional PPP aggregate or the frozen prospective cohort.

The economic-data MCP completion audit confirms that FRED/ALFRED is the only
connected source with true vintages. No compatible quarterly China real-GDP
series is exposed, and additional Argentina, Saudi Arabia, and Russia candidates
do not have the pre-2021 seasonally adjusted initial-release history needed for
the matched-origin design. Verified other-emerging coverage therefore remains
17.7% of its 2024 PPP block; no mixed-quality seven-region first-release aggregate
is emitted. These provider constraints are frozen in
`json/economic_data_mcp_audit.json` and summarized by
`json/provider_attestation_status.json`.

A second financial challenger now adds two observable market dimensions: the
Moody's Baa–Treasury spread and VIX. Its 21-origin nested test worsens aggregate
MAE by 7.4% and wins only two of seven regions, so it fails the gate. The selected
regional model and prospective shadow cohort remain unchanged.

## Publication gate

Publication remains blocked until as-of integrity and target provenance pass,
the candidate beats the best matched-origin naive benchmark with paired block-
bootstrap uncertainty, interval coverage is reported, eight frozen prospective
first releases are complete, and all source-composition and reproducibility
checks pass. Until then all user-facing output says “research candidate.”
