> **ARCHIVED — historical record.** This 2026-08-21 audit drove the current
> system rebuild and is retained for provenance only. Do **not** treat its
> "must fix" items as open work: their current status is tracked in
> `../HANDOFF.md` (methodology-audit status table). Read that first.

# Economic and Methodological Review: Global GDP Nowcast

**Review date:** 2026-08-21
**Scope:** Economic design, target definition, data construction, estimation, validation, forecast interpretation, and model governance.
**Repository state reviewed:** Current working tree and stored outputs. Existing files were not changed.
**Bottom line:** This is a thoughtful research prototype, but it is **not yet a validated real-time global GDP nowcast**. The primary target concept and several modeling choices are reasonable. However, the current backtest is a latest-vintage, full-quarter pseudo-out-of-sample exercise; several hyperparameters were optimized on that same exercise; the object called a DFM does not use its dynamic/Kalman estimate for prediction; and one documented elastic-net bias correction has no effect. Until the Priority 0 items below are addressed, the displayed point estimate and the declared model “winner” should be treated as illustrative rather than as evidence of real-time forecasting accuracy.

## Executive assessment

### What is economically sound

- A PPP-weighted real world GDP target is an appropriate concept for measuring aggregate global activity, assuming the Haver series metadata and construction match the repository documentation.
- Converting a seasonally adjusted quarterly real GDP level to compounded quarter-on-quarter annualized growth is mathematically valid. Because this measure is very volatile, especially in 2020, the product should also report non-annualized q/q and y/y growth.
- The panel includes economically relevant coincident and leading information: world industrial production, world trade, PMI/CLI, retail activity, financial conditions, commodity prices, and confidence.
- Expanding-window refits, regularization, time-ordered cross-validation, and additive linear decompositions are all defensible building blocks.
- The code has useful mechanical tests. All 15 tests passed in the reviewed environment. These tests establish internal invariants such as additivity and bounds; they do not establish economic accuracy or real-time validity.

### What is not yet supported

- The reported backtest does not establish how the model would have performed with the information actually available on each historical date.
- The stored result that elastic net is the winner is not an untouched out-of-sample finding. Model architecture, factor count, ridge penalty, trend window, one-standard-error rule, and the output cap were assessed or swept against the same 73-quarter record.
- The “DFM” is operationally a static PCA bridge regression. Its Kalman-smoothed factor is diagnostic only.
- The four displayed post-GDP quarters are not one homogeneous forecast horizon. In the reviewed snapshot, 2026Q2 uses three months per indicator, 2026Q3 uses only one month of trade/IP and two months for most other indicators, and 2026Q4–2027Q1 are AR(1) extrapolations. All four are nevertheless marked `is_forecast=True`.

## Priority-ranked change list

| Rank | Priority | Change | Why it matters |
|---:|:---:|---|---|
| 1 | P0 | Build an explicit real-time/vintage backtest with release calendars and ragged edges | The current accuracy numbers use revised data and complete target-quarter information, so they do not measure operational nowcast performance. |
| 2 | P0 | Separate model development from final evaluation; stop tuning against the reported backtest | Repeated selection on the same 73 quarters makes the winner and RMSE optimistic, especially with only seven designated stress observations. |
| 3 | P0 | Make the GDP target fail closed and prohibit concept-changing fallbacks | Annual World Bank growth interpolated to quarters is not a quarterly GDP target; heuristic IMF selection and silent source changes can change the estimand. |
| 4 | P0 | Either implement a real state-space DFM or rename the current model “static PCA bridge” | The Kalman estimate does not enter prediction, the model drops missing rows, and it does not perform the core ragged-edge function of a nowcasting DFM. |
| 5 | P0 | Correct the elastic-net trend/intercept bug and internal-CV leakage; remove the redundant raw-plus-PCA feature design | The documented trend correction has no effect, PCA sees internal validation periods, and duplicated linear features make the elastic-net penalty representation-dependent. |
| 6 | P1 | Add naive and professional benchmarks, uncertainty intervals, and statistical comparison | A model should beat realistic baselines by horizon; current point RMSEs alone, without uncertainty, are insufficient. |
| 7 | P1 | Define forecast origins and label backcast, nowcast, and forecast horizons separately | The dashboard currently conflates complete-quarter estimates, partial-quarter estimates, and unvalidated multi-quarter extrapolations. |
| 8 | P1 | Align panel geography with PPP-weighted world GDP or adopt a regional bottom-up architecture | The “global-only” panel still contains several US financial proxies and has weak direct representation of China, India, and other large EM economies. |
| 9 | P1 | Replace blanket interpolation/complete-case handling with release-aware missing-data treatment | Linear interpolation can use later observations, and dropping every row with any missing value discards the ragged edge that a nowcast must use. |
| 10 | P1 | Rework winner selection and stress evaluation | The minimax regime rule is driven by seven ex-post-classified crisis quarters and an output cap tuned on those crises. |
| 11 | P2 | Standardize transformations and economic labels; model lags explicitly | Mixed horizons can be useful but need economic justification, and several labels overstate what the underlying series measures. |
| 12 | P2 | Treat decomposition as predictive attribution, not economic causation; fix fit statistics | The bars are algebraic contributions from an unstable linear representation, and the DFM’s reported R-squared can hide mean bias. |
| 13 | P2 | Add reproducibility, provenance, and economic-validity tests | A refresh can silently change sources, features, history, or model winner without a durable audit trail. |

## Detailed findings and implementation requirements

### P0-1. The backtest is not real-time and does not match the live nowcast information set

**Evidence in the repository**

- `py/04_backtest.py:65-90` trains through the preceding quarter and applies the models to all three already-realized months of the target quarter.
- `py/haver_client.py` retrieves the current history of each series but does not request or persist vintage/as-of data or release timestamps.
- `py/01_build_panel_real.py:1043-1045` constructs one latest-vintage panel and interpolates it before any historical split.
- The operational output can use partial quarters, while the backtest rejects target slices with any missing monthly value (`py/04_backtest.py:72-75`). Therefore, reported performance is for an end-of-quarter information set, not for the partial-quarter estimates shown live.

This is more accurately called a **latest-vintage quarterly bridge hindcast**. Forecast literature treats the vintage and release calendar as part of the information set. The [New York Fed nowcasting methodology](https://www.newyorkfed.org/research/staff_reports/sr830/) emphasizes incorporating releases as they become available, while the [ECB real-time data-flow framework](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1564.pdf) treats mixed frequency and the ragged edge as missing-data problems handled in state space. The Philadelphia Fed shows that latest-available data can make RMSE and MAE deceptively low relative to real-time evaluation ([Croushore and Stark](https://www.philadelphiafed.org/the-economy/macroeconomics/forecasting-with-a-real-time-data-set-for-macroeconomists)).

**Required implementation**

1. Introduce an `information_date` or `forecast_origin` dimension.
2. Store, for every observation, at least `reference_period`, `release_date`, `vintage_date`, `value`, `source`, `series_id`, `frequency`, `seasonal_adjustment`, and `status` (observed/interpolated/forecast).
3. Define standard evaluation origins, for example month-end or a fixed day in each month from the first month of a quarter through the GDP release date.
4. At each origin, expose only observations released by that date and recreate the true ragged edge.
5. Use genuine archived vintages where available. If some series lack vintages, use documented publication-lag pseudo-real-time data and label the evaluation accordingly.
6. Score against several target vintages: first release, a fixed later release, and latest revised. State which one governs model selection.

**Acceptance criteria**

- A unit test proves that no observation with `release_date > information_date` reaches fitting or prediction.
- Backtest output contains one row per forecast origin and target quarter, including horizon and data-coverage metadata.
- Performance is reported separately for early-, mid-, and late-quarter nowcasts and post-quarter estimates.

### P0-2. The same historical record has been used repeatedly for model and hyperparameter selection

`py/model_lib.py:43-109` documents sweeps or ablations for factor count, ridge lambda, the one-standard-error rule, and the output-cap multiplier against the same walk-forward record. The comments around `fit_dfm` also document multiple choices accepted or rejected using this record. This is valuable model development, but it converts the reported backtest into a development set.

The output cap is especially consequential: it was selected by sweeping values against crisis errors. In the current stored backtest, elastic net is nearly exact for 2020Q2 (-21.21 predicted versus -21.35 actual) but misses the 2020Q3 rebound by 17.81 annualized percentage points. With only seven “stressed” quarters, a few such observations dominate the winner.

**Required implementation**

- Freeze a model-development period, a temporally later validation period, and an untouched final test period; or use fully nested expanding-window tuning inside each historical origin.
- Put every choice—feature set, transformations, lags, factor count, penalties, trend handling, caps, regime weights—inside the tuning boundary.
- Do not use the final test set to choose an output cap or winner rule.
- Maintain a model registry/version so later experimentation does not overwrite the evidence for the production specification.
- If the sample is too short for a credible final test, report that limitation and use rolling-origin bootstrap/model-confidence-set methods rather than asserting a winner.

**Acceptance criteria**

- The final reported performance comes from origins never used for architecture or hyperparameter choices.
- The report lists the date on which the specification was frozen.
- Re-running model development cannot alter the locked final-test artifact.

### P0-3. The target can silently change into a different economic object

The Haver primary target is conceptually appropriate if verified. The fallback chain is not equivalent:

- IMF series selection relies partly on label heuristics and duplicate removal (`py/01_build_panel_real.py:742-853`).
- If Haver and IMF fail, annual World Bank GDP growth is forward-filled, centered-smoothed, and resampled to quarters (`py/01_build_panel_real.py:859-899`). This fabricates a low-frequency quarterly path, can use future annual information through centered smoothing, is not seasonally adjusted q/q growth, and is nevertheless named `gdp_growth_saar`.
- Feature fallbacks also change concepts under the same name: OECD CLI for PMI, EEM equity returns for EMBI spread changes, and potentially VIX for NFCI.

The OECD explicitly describes CLI as qualitative information about turning points around trend, not a quantitative PMI substitute, and notes that CLI is revised because whole-series filters are used ([OECD CLI FAQ](https://www.oecd.org/en/data/insights/data-explainers/2024/04/composite-leading-indicators-frequently-asked-questions.html)).

**Required implementation**

- Fail the production run if a validated quarterly world GDP target is unavailable. Never substitute interpolated annual growth for quarterly GDP.
- Query IMF with explicit codes for area, indicator, transformation, seasonal adjustment, unit, and frequency. Validate uniqueness and expected ranges.
- Persist source metadata and a target checksum in every output.
- Treat materially different feature proxies as different feature names/model versions. Do not splice different concepts without an overlap calibration, splice dummy, and stability test.
- Verify and document whether world GDP is direct or indirect seasonally adjusted, how PPP weights change, and how chain linking is handled. The [IMF Quarterly National Accounts Manual](https://www.imf.org/external/pubs/ft/qna/) explains why benchmarking, seasonal adjustment, aggregation, and chain linking need an explicit construction order.

**Acceptance criteria**

- A schema validator rejects wrong frequency, unit, seasonal-adjustment status, duplicate periods, implausible ranges, and unexpected coverage.
- The output identifies the precise target vintage and source; a fallback cannot silently preserve the same model ID.

### P0-4. The DFM is not operationally a dynamic factor model

`fit_dfm` computes a scalar AR(1) and Kalman smoother for the first factor, but `py/model_lib.py:196-250` labels this diagnostic only. Prediction and the GDP bridge use raw static principal components (`py/model_lib.py:252-306`). All missing monthly rows are dropped at entry (`py/model_lib.py:160`).

That implementation is a regularized **static diffusion-index/PCA bridge model**, not the two-step DFM claimed in `py/02_estimate_dfm.py`. In the cited DGR method, principal components initialize parameters and the factors are then estimated via the Kalman smoother; the published abstract describes exactly those two steps ([Doz, Giannone, and Reichlin, 2011](https://doi.org/10.1016/j.jeconom.2011.02.012)). A nowcasting DFM’s practical advantage is precisely its ability to combine mixed-frequency releases with irregular missingness.

**Required implementation**

Choose one of two honest paths:

1. Rename the model and documentation to “ridge-regularized static PCA bridge,” removing claims that its Kalman stage drives the estimates; or
2. Implement a proper multi-factor state-space model in which filtered/smoothed factors feed the target equation, missing observations are handled directly, and predictions are conditioned on the data available at each origin.

For production nowcasting, option 2 is preferable. The number of factors and factor dynamics must be selected inside the nested real-time evaluation, not on the final backtest.

### P0-5. Elastic-net preprocessing and level handling are methodologically incorrect

There are three separate problems.

**A. The trailing-trend correction cancels.** `py/model_lib.py:362-366` subtracts the trailing mean, but `ElasticNet` retains its default `fit_intercept=True` at lines 399-402. Adding the trend back at lines 409-410 therefore recovers the full-sample level. Direct checks on the reviewed data produced:

| Training cutoff | Full training mean | Trailing-20-quarter mean | Elastic-net constant |
|---|---:|---:|---:|
| 2011Q4 | 3.8441 | 3.3462 | 3.8441 |
| 2015Q4 | 3.6806 | 3.4329 | 3.6806 |
| 2019Q4 | 3.6208 | 3.4167 | 3.6208 |
| 2025Q4 | 3.6161 | 3.6363 | 3.6161 |

Thus the documented elastic-net trend safeguard has no predictive effect. If a trailing level is desired, set `fit_intercept=False` after demeaning or model the level explicitly. Re-evaluate the economic rationale; do not assume a 20-quarter mean is optimal.

**B. PCA leaks across the internal CV folds.** PCA is fitted on the complete outer training window at lines 368-371, before `TimeSeriesSplit` is run at lines 373-381. Internal validation observations influence the PCA loadings. PCA and every learned transformation must be fitted separately inside each time-series CV training fold.

**C. Raw indicators and their PCs are duplicated features.** The feature matrix concatenates `Zq` with principal components computed from the same `Zq`. This adds no new linear information. Elastic-net penalties are not invariant to duplicated or rotated representations, so coefficients, sparsity, attribution, and effective regularization depend on this arbitrary duplication.

**Required implementation**

- Choose either regularized raw indicators or factor scores as the predictive representation, or use a formally specified factor-augmented design whose penalty structure is identified.
- Put monthly/quarterly scaling, PCA, and regression inside a fold-safe estimator.
- Correct the intercept logic and add a test showing that changing the trend window changes predictions when intended.
- Require a materially larger initial estimation sample than 12 quarters for any model with this feature count, or use a parsimonious fixed specification until enough data accumulate.

## Priority 1 findings

### P1-6. Benchmarks, uncertainty, and forecast-comparison evidence are missing

The repository compares only two related high-dimensional linear models. On the current 73-quarter latest-vintage sample, the stored results are:

| Model | Calm RMSE | Stress RMSE | Overall RMSE |
|---|---:|---:|---:|
| DFM label / static PCA bridge | 1.455 | 12.395 | 4.080 |
| Elastic net | 1.646 | 8.052 | 2.944 |
| Expanding historical-mean benchmark (independent review calculation) | **1.367** | 18.525 | 5.882 |

The elastic net improves crisis and overall error but does not beat the simple mean in calm quarters; the PCA bridge is also slightly worse than the mean in calm periods. This does not invalidate the models, but it shows that “winner” is conditional on the stress-weighted objective.

Add, at minimum, expanding mean, trailing mean, AR benchmark, direct PMI/IP bridge, and available consensus/institutional forecasts at matched origins. Report MAE, RMSE, bias, median absolute error, directional accuracy, and performance by origin/horizon. Use block bootstrap confidence intervals and a time-series forecast-comparison procedure where sample size permits. Produce empirical or model-based predictive intervals and assess coverage/calibration; do not use an ad hoc hard cap as a substitute for uncertainty modeling.

### P1-7. Output horizons are conflated

`forecast_quarters` averages whatever observations happen to exist in a quarter (`py/model_lib.py:500-528`); `resample().mean()` ignores missing months. It then labels every post-target row as forecast. In the reviewed snapshot:

- 2026Q2 is a complete-quarter estimate with three monthly observations per feature.
- 2026Q3 is a partial-quarter estimate: one month for trade/IP and two for most other features.
- 2026Q4 and 2027Q1 contain no observed monthly features and are mechanical AR(1) extrapolations.

Introduce `estimate_type` values such as `backcast`, `nowcast_partial`, `nowcast_complete`, and `forecast`, plus `information_date`, `months_available_by_series`, and `forecast_horizon`. Backtest every displayed horizon using the matching historical information pattern. Do not market the two AR(1)-extrapolated quarters as validated model forecasts until their horizon-specific performance is measured.

### P1-8. Geographic information does not match the global target closely enough

The panel excludes six explicitly US-only indicators, but it still uses the S&P 500, Philadelphia Semiconductor Index, US Treasury yield curve, VIX, and broad USD index. These may transmit global information, but “global-only” is inaccurate. Direct indicators for China, India, and other large PPP-weighted emerging economies are limited, while OECD aggregates are overrepresented.

Preferred architecture:

1. Build country or regional nowcasts for at least the US, euro area, China, India, Japan, other advanced economies, and other EM economies.
2. Aggregate growth using documented, time-varying PPP GDP weights consistent with the target.
3. Allow a global factor plus regional factors and region-specific release calendars.
4. Compare this bottom-up result with the top-down world bridge; disagreement is useful model uncertainty.

At minimum, rename the current panel “global activity plus US/global financial proxies,” add direct China/India activity indicators, and quantify coverage by target PPP weight.

### P1-9. Missing-data handling can introduce look-ahead and discards information

`panel.interpolate(limit=2)` is applied to the entire latest-vintage panel without distinguishing releases, frequencies, or economically valid fill rules. Interior linear interpolation can use a later value. Both fitting functions then use complete monthly cases only. These choices are incompatible with real-time ragged-edge inference.

- Do not interpolate market data, surveys, flows, and low-frequency series with one blanket rule.
- Carry missing values with provenance.
- Use state-space/Kalman treatment, release-aware forecasting of missing cells, or feature-specific rules fitted only on data available at the origin.
- Add missingness/coverage indicators where publication delays themselves may be informative.

### P1-10. The stress-regime winner rule is fragile

The `max(calm_RMSE, stressed_RMSE)` rule at `py/04_backtest.py:115-126` effectively selects on seven stress observations because their annualized errors are much larger. Stress windows are defined after observing history; 2020Q4 and 2009Q3 are labeled calm despite being crisis recoveries. No uncertainty is reported around regime RMSE.

Use a loss function fixed before final evaluation and tied to the application. Report pooled performance and explicit user-weighted tail loss rather than a single winner flag. Run leave-one-crisis-out and leave-one-quarter-out sensitivity, bootstrap the winner frequency, and consider model averaging only if weights are estimated within training data. If tail protection is essential, model the predictive distribution or regime process rather than tuning a hard output bound on the realized crisis sample.

## Priority 2 findings

### P2-11. Transformations and economic labels need tighter discipline

- The target is q/q annualized, while predictors mix levels, 3-month annualized growth, y/y changes, and price returns. This can be predictive, but transformations and lags should be chosen within training data and justified by release timing.
- Oil and copper prices combine demand and supply shocks. Consider decomposing commodity shocks rather than assigning a stable contemporaneous sign.
- The Philadelphia Semiconductor Index is an equity-price/expectations proxy, not direct “AI / tech capex.” Relabel it and consider semiconductor sales, equipment orders, or capex data.
- OECD CLI is not PMI and should remain a separately named feature if used.
- COVID stringency is an equal-country average with changing coverage, then set to zero after the source ends. A fixed-country, PPP-weighted series or simple pandemic intervention variables would align better with global GDP.
- Add economically motivated lag candidates for yield curves, financial conditions, and surveys; select them inside the nested time-series procedure.

### P2-12. Decomposition is predictive attribution, not causal contribution

The decomposition is algebraically additive, which is useful. It is not a national-accounts contribution or causal estimate. Correlated indicators can exchange weight across samples; the raw-plus-PCA elastic-net design makes this worse. Dashboard language should say “model-implied predictive attribution” and explain that residual bars are unexplained fit error, not an economic driver.

Also replace `1 - resid.var()/y.var()` (`py/model_lib.py:283` and `415`) with a conventional SSE/SST statistic or clearly label the current variance-explained calculation. Using residual variance removes mean error and can overstate fit when the DFM intercept is deliberately shifted.

### P2-13. Reproducibility and economic-validity controls are incomplete

Every run should emit a machine-readable manifest containing source series, fallback path, fetch time, vintage, last observation, frequency, transform version, interpolation/imputation status, target definition, panel columns, code commit, model version, and hyperparameters. Fail the run—or at least block publication—when source composition changes unexpectedly.

Add tests for:

- release-date leakage and vintage reconstruction;
- partial-quarter aggregation and horizon labels;
- source/fallback schema and target invariance;
- no centered/future interpolation;
- fold-local scaling/PCA;
- trend/intercept behavior;
- benchmark generation and matched sample sizes;
- prediction-interval coverage reporting;
- model attribution stability under small sample changes;
- reproducibility from a frozen input snapshot.

## Recommended implementation sequence for another AI

1. **Freeze and archive the current prototype.** Save its data/output manifest and label its evidence “latest-vintage development backtest.”
2. **Build the as-of data layer.** This is the foundation; do not optimize models before origins, releases, vintages, target releases, and missingness are correct.
3. **Make target validation fail closed.** Remove annual interpolation from the production path and make concept-changing feature fallbacks explicit model variants.
4. **Create a matched-origin evaluation harness.** Add naive benchmarks and horizon-specific scorecards before changing model algorithms.
5. **Correct elastic net.** Fix the intercept, put preprocessing inside time splits, remove redundant features, and retune only inside the allowed development/nested window.
6. **Implement or rename the DFM.** Prefer a state-space mixed-frequency/ragged-edge model and compare it with a clearly named static bridge.
7. **Add uncertainty and model-governance rules.** Freeze loss functions, model versions, test periods, and publication gates.
8. **Improve global representation and horizon forecasting.** Add regional blocks/bottom-up aggregation and validate each displayed forecast horizon.
9. **Update dashboard semantics last.** Distinguish backcast/nowcast/forecast, show information date and coverage, add intervals, and describe attributions as predictive rather than causal.

## Minimum publication gate

Do not call the output a validated real-time nowcast until all of the following are true:

- Historical predictions are reconstructed from as-of information sets or are explicitly labeled pseudo-real-time with documented limitations.
- The production target cannot fall back to interpolated annual GDP.
- The final evaluation period was not used to choose models, hyperparameters, caps, transformations, or winner rules.
- At least one model beats agreed naive benchmarks at the operational forecast origins, with uncertainty around the comparison.
- The displayed estimate includes a calibrated interval, information date, data coverage, target vintage, model version, and correct horizon label.
- “DFM,” “global-only,” “driver,” and “forecast” are used consistently with what the code actually computes.

## Overall conclusion

The repository contains a promising, transparent prototype and several good engineering instincts. The main problem is not that PCA or elastic net are inherently unsuitable; it is that the information set, model-selection boundary, target fallback, and model labels do not yet match the economic claims. Fixing the real-time data and evaluation design should come before further coefficient, factor, or cap tuning. Once those foundations are corrected, the existing static bridge and elastic net can serve as useful benchmarks for a genuine ragged-edge DFM or regional global-nowcast system.
