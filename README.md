# Doyaji

A fast, Pythonic multi-asset portfolio and strategy backtesting toolkit structured as a `uv` workspace monorepo:

- **`doyaji-core`** (`packages/core`, `import doyaji`): Headless NumPy + SQLite WAL backtesting engine with pluggable strategies, look-ahead protection, and institutional performance metrics (`TWRR`, `CAGR`, `XIRR`, `Modified Dietz`, `MDD`, `Sharpe`, `Sortino`, `Calmar`, `beta`/`correlation`, rolling N-year risk).
- **`doyaji-cli`** (`packages/cli`, `doyaji`): Fast, `clig.dev`-compliant CLI built for both humans and AI agents (compact `--json` summaries, single-call multi-strategy `compare`, `schema`, `--offline`, `--dry-run`).

## Installation

```bash
# Homebrew (macOS — includes charts)
brew install parksb/x/doyaji

# Python CLI via uv
uv tool install doyaji-cli
# or with interactive HTML/terminal charts
uv tool install "doyaji-cli[charts]"

# Python library only (headless core)
uv add doyaji-core
```

## Quickstart

```bash
uv sync --all-packages

# Run an inline allocation
uv run doyaji run "VOO:60,VGIT:40" --start 2015-01-01 --benchmark SPY --rolling 3,5

# Compare mixed strategies (inline, TOML, Python file) in one call
uv run doyaji compare \
  "60_40=VOO:60,VGIT:40" \
  examples/all_weather.toml \
  examples/halloween.py:Halloween \
  --start 2018-07-01 --benchmark SPY --json

# Long-horizon backtest with proxy stitching, KRW conversion, CPI deflation, and HTML report
uv sync --all-packages --extra charts
uv run doyaji run examples/all_weather.toml --currency KRW --real --rolling 3,5 --plot --html report.html

# Sweep weight grid and rank top portfolios in one call
uv run doyaji sweep VOO,VGIT --step 10 --start 2015-01-01 --benchmark SPY --sort sharpe --top 5
```

## Python Library API

### Declarative Allocation

```python
from datetime import date
import doyaji

result = doyaji.run(
    doyaji.Allocation({"VOO": 0.6, "VGIT": 0.4}, rebalance="quarterly"),
    start=date(2015, 1, 1),
    end=date(2025, 12, 31),
    benchmark="SPY",
    rolling_years=(3, 5),
)
print(result.summary.cagr, result.summary.mdd.depth)
```

### Pure-Function Weight Strategy

```python
def trend_filter(ctx: doyaji.Context) -> dict[str, float] | None:
    prices = ctx.history("SPY", 200)
    if len(prices) < 200:
        return None
    return {"SPY": 1.0} if prices[-50:].mean() > prices[-200:].mean() else {"SGOV": 1.0}


result = doyaji.run(trend_filter, tickers=["SPY", "SGOV"], start=date(2015, 1, 1))
```

### Custom Order Strategy

Implement `on_bar(self, ctx: doyaji.Context) -> None` (see [examples/halloween.py](examples/halloween.py)).

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```
