---
name: doyaji-backtest
description: Run fast, low-token portfolio and strategy backtests using the doyaji CLI instead of writing ad-hoc Python scripts.
---

# Doyaji CLI Guide for AI Agents

Always prefer `doyaji` with `--json` over writing custom backtest scripts. Default `--json` returns a compact ~400-token summary (no raw daily arrays unless `--include series,trades` is passed).

## Core Commands

```bash
# Single backtest (inline weights, TOML file, or Python path.py:Symbol)
uv run doyaji run "VOO:60,VGIT:40" --start 2015-01-01 --benchmark SPY --rolling 3,5 --json

# Compare N scenarios in ONE call (shared price matrix, single cache read)
uv run doyaji compare \
  "a=VOO:60,VGIT:40" \
  "b=VOO:70,VGIT:30" \
  ./portfolios/all_weather.toml \
  ./examples/halloween.py:Halloween \
  --start 2018-07-01 --benchmark SPY --rolling 3,5 --json

# Sweep weight grid on one shared price matrix and rank top N
uv run doyaji sweep VOO,VGIT --step 10 --start 2015-01-01 --sort sharpe --top 5 --json

# Validate config or inspect JSON schemas without downloading data
uv run doyaji run ./portfolios/all_weather.toml --dry-run --json
uv run doyaji schema portfolio
uv run doyaji schema result

# Manage local SQLite cache ($XDG_CACHE_HOME/doyaji/prices.db)
uv run doyaji cache status --json
uv run doyaji cache update VOO VGIT SPY --start 2015-01-01 --json
```

## Key Flags

- `--offline`: Cache-only mode (fast, sandbox-safe; returns `CACHE_MISS` JSON error on stderr if missing).
- `--rebalance none|monthly|quarterly|yearly`, `--drift-band 0.05`, `--monthly-add 1000`, `--fee-bps 5`, `--integer`.
- `--proxy GLDM=GLD,GC=F`, `--currency KRW`, `--real` (US CPI via `FRED:CPIAUCSL`), `--csv-dir ./data`.
- `--plot` (terminal chart) and `--html report.html` (standalone interactive report; requires `--extra charts`).
- `--normalize`: Auto-normalize inline/TOML weights to sum to `1.0`.
- `--include series,trades`: Opt in to full daily equity/NAV arrays or trade logs (omit to save tokens).
- Exit codes: `0` success, `1` runtime/cache error, `2` usage/validation error. Errors go to `stderr` as `{"error": {"code", "message", "hint"}}` in `--json` mode.
