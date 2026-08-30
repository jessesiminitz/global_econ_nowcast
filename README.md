# Global GDP research nowcast

This repository estimates PPP-weighted world real GDP growth from a monthly
global-activity panel. It is a governed **research system**, not yet a validated
real-time forecasting product; all user-facing output reads "research candidate"
until the publication gate is met.

## Start here

**[`HANDOFF.md`](HANDOFF.md) is the single consolidated reference** — system
overview, model identities and registry states, full pipeline order and
preconditions, architecture, data/target rules, evaluation and governance, the
publication gate, the methodology-audit status table, and open items. Read it
before changing data, models, evaluation, or claims. `CLAUDE.md` carries the
non-negotiable invariants. The 2026-08-21 methodology review is retained for
provenance at `archive/ECONOMIC_METHODOLOGY_REVIEW_2026-08-21.md`.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPYCACHEPREFIX=/tmp/nowcast_pycache .venv/bin/python -m pytest -q tests
```

The networked refresh (`py/01_build_panel_real.py`) requires `HAVER_API_KEY`;
set `NOWCAST_INFORMATION_DATE=YYYY-MM-DD` for a historical or frozen run. The
full run order is in `HANDOFF.md`.
