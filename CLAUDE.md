# Repository guidance

This is a governed global GDP research-nowcast pipeline. **Read `HANDOFF.md`
before changing data, models, evaluation, or claims** — it is the single
consolidated reference (system overview, pipeline, architecture, data/target
rules, publication gate, methodology-audit status, and open items). The
prior `README.md` and the 2026-08-21 methodology review
(`archive/ECONOMIC_METHODOLOGY_REVIEW_2026-08-21.md`) are superseded by it.

The non-negotiable invariants are repeated here because this file is loaded
first; `HANDOFF.md` carries the rest.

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

The full pipeline order and preconditions are documented in `HANDOFF.md`.
`01_build_panel_real.py` is the only networked stage. `.env` is ignored and may
contain Haver/FRED keys. The single dynamic-factor entry point is
`06_estimate_dynamic_factor.py`; `02_estimate_static_pca.py` is the static PCA
bridge (there is no `02_estimate_dfm.py`).
