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

- `--offline`: Cache-only mode (returns structured `CACHE_MISS` JSON error on stderr if missing). Local `--csv-dir` files bypass the SQLite cache and work offline directly.
- `--rebalance none|monthly|quarterly|yearly`, `--drift-band 0.05`, `--monthly-add 1000`, `--fee-bps 5`, `--slippage-bps 5`, `--integer`.
- `--execution close|next_close`, `--warmup 200`: Defer tactical fills to next bar's close and pre-load lookback history prior to `--start`.
- `--rf 4%|FRED:DTB3|SHY`, `--cash-yield rf|4%|SHY`: Constant or time-varying risk-free rate and idle cash interest (automatically CPI-deflated when `--real` is set).
- `--proxy GLDM=GLD,GC=F`, `--currency KRW`, `--asset-currency TICKER=CCY`, `--real`, `--csv-dir ./data`: Per-asset currency normalization (including cross-currency proxies and built-in FRED long-term FX fallbacks such as `KRW=X -> FRED:DEXKOUS`) with `--capital` and `--monthly-add` in the reporting currency.
- `--frequency auto|daily|weekly|monthly|quarterly|yearly`, `--calendar union|intersection|benchmark`: Automatic frequency detection for monthly/weekly/daily annualization and multi-exchange calendar alignment.
- `--plot` (terminal chart) and `--html report.html` (standalone interactive report).
- `--normalize`: Auto-normalize inline or TOML weights to sum to `1.0`.
- `--include series,trades`: Opt in to full equity/NAV arrays or trade logs.
- Exit codes: `0` success, `1` runtime/cache error, `2` usage/validation error. Errors go to `stderr` as `{"error": {"code", "message", "hint"}}` in `--json` mode.
