# Repository guidance

This is a governed global GDP research-nowcast pipeline. Read
`ECONOMIC_METHODOLOGY_REVIEW.md` and `README.md` before changing data, models,
evaluation, or claims.

## Non-negotiable invariants

- Never describe `static_pca_bridge_v1` as a dynamic factor model.
- Never use annual-to-quarterly GDP interpolation as the quarterly target.
- Never expose an observation with `release_date > information_date`.
- Never silently substitute a different economic concept under the same feature
  or model ID.
- Never fit preprocessing on a time-series validation period.
- Never call predictive attribution causal or a national-accounts contribution.
- Never emit a “winner” when `model_registry.json` has no qualifying champion.
- Never default the exporter to a model when evaluation artifacts are missing.

## Commands

Use the repository virtual environment and set a writable cache location if the
host Python cache is restricted:

```bash
PYTHONPYCACHEPREFIX=/tmp/nowcast_pycache .venv/bin/python -m pytest -q tests
PYTHONPYCACHEPREFIX=/tmp/nowcast_pycache .venv/bin/python py/04_backtest.py --quick
```

The full pipeline order is documented in `README.md`. `01_build_panel_real.py`
is the only networked stage. `.env` is ignored and may contain Haver/FRED keys.

## Architecture

- `data_contracts.py` owns Observation/Forecast schemas, target validation,
  estimate types, and SQLite as-of queries.
- `model_lib.py` owns the static PCA benchmark, fold-safe raw elastic net,
  mixed-frequency state-space candidate, affine quarter forecasting, intervals,
  and migration alias.
- `04_backtest.py` owns monthly matched origins, benchmarks, bootstrap
  comparisons, research-candidate selection, and the no-champion gate.
- `05_export.py` requires both evaluation and registry artifacts.
- `08_build_dashboard.py` generates the checked-in HTML/PDF surface from the
  versioned JSON bundle; do not hand-edit generated HTML.
- `07_build_manifest.py` records and verifies deterministic checksums.

Current source histories are release-lag reconstructions. A provider adapter may
add true vintages through the same SQLite schema, but must never relabel a
reconstruction as `true_vintage`.
