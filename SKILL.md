---
name: doyaji
description: Run portfolio and strategy backtests using the doyaji CLI instead of writing ad-hoc Python scripts.
---

# Doyaji CLI Guide for AI Agents

Prefer `doyaji` with `--json` over writing ad-hoc backtest scripts. Default `--json` returns structured analytics without daily time-series arrays (pass `--include series,trades` only when raw daily series or trade logs are needed).

## Core Commands

```bash
# Single backtest (inline weights, TOML file, or Python path.py:Symbol)
doyaji run "VOO:60,VGIT:40" --start 2015-01-01 --benchmark SPY --rolling 3,5 --json

# Compare N scenarios in one call on shared market data
doyaji compare \
  "a=VOO:60,VGIT:40" \
  "b=VOO:70,VGIT:30" \
  ./portfolio.toml \
  ./strategy.py:MyStrategy \
  --start 2015-01-01 --benchmark SPY --rolling 3,5 --json

# Sweep weight grid and rank top N
doyaji sweep VOO,VGIT --step 10 --start 2015-01-01 --sort sharpe --top 5 --json

# Validate config or inspect JSON schemas without downloading data
doyaji run ./portfolio.toml --dry-run --json
doyaji schema portfolio
doyaji schema result

# Manage local cache
doyaji cache status --json
doyaji cache update VOO VGIT SPY --start 2015-01-01 --json
```

## Key Flags

- `--offline`: Cache-only mode (returns structured `CACHE_MISS` JSON error on stderr if missing).
- `--rebalance none|monthly|quarterly|yearly`, `--drift-band 0.05`, `--monthly-add 1000`, `--fee-bps 5`, `--integer`.
- `--proxy GLDM=GLD,GC=F`, `--currency KRW`, `--real`, `--csv-dir ./data`.
- `--plot` (terminal chart) and `--html report.html` (standalone interactive report).
- `--normalize`: Auto-normalize inline or TOML weights to sum to `1.0`.
- `--include series,trades`: Opt in to full daily equity/NAV arrays or trade logs.
- Exit codes: `0` success, `1` runtime/cache error, `2` usage/validation error. Errors go to `stderr` as `{"error": {"code", "message", "hint"}}` in `--json` mode.
