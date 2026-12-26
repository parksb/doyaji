# Doyaji

A scriptable portfolio and strategy backtesting toolkit, available as a command-line tool (`doyaji`) and a library (`doyaji-core`).

Define allocations in TOML or write custom strategies as Python functions and classes, run or compare them on shared historical data, and inspect results as terminal tables, structured JSON, or standalone HTML reports.

![Doyaji CLI comparison output](docs/images/cli-compare.png)

## Installation

### CLI

```bash
# Homebrew (macOS, includes HTML and terminal charts)
brew install parksb/x/doyaji

# Python via uv
uv tool install doyaji-cli

# Include interactive HTML and terminal charts
uv tool install "doyaji-cli[charts]"
```

### Library

```bash
uv add doyaji-core
# or
pip install doyaji-core
```

## CLI Usage

### Run a portfolio or strategy

Targets can be inline weights, a TOML file, or a Python `file.py:Symbol` reference.

```bash
# Inline allocation
doyaji run "VOO:60,VGIT:40" --start 2015-01-01 --benchmark SPY --rolling 3,5

# TOML configuration
doyaji run examples/all_weather.toml --currency KRW --real

# Custom Python strategy with next-bar execution and T-bill risk-free rate
doyaji run examples/halloween.py:Halloween --start 2020-01-01 --integer \
  --execution next_close --rf FRED:DTB3 --cash-yield rf

# Multi-currency portfolio in KRW with cross-currency proxy and shared trading days
doyaji run "IVV:50,136340.KS:50" --start 2015-01-01 --currency KRW \
  --capital 50000000 --calendar intersection
```

### Compare strategies

`compare` accepts any mix of inline allocations, TOML files, and Python strategies in a single run:

```bash
doyaji compare \
  "60_40=VOO:60,VGIT:40" \
  examples/all_weather.toml \
  examples/halloween.py:Halloween \
  --start 2010-01-01 --benchmark SPY --proxy VOO=SPY --rolling 3,5
```

### Sweep allocations

`sweep` evaluates a grid of weight combinations and rebalancing schedules, then ranks the results by `sharpe`, `cagr`, `twrr`, `calmar`, `mdd`, or `volatility`:

```bash
doyaji sweep VOO,VGIT --step 10 --start 2015-01-01 --sort sharpe --top 5
```

### Reports and output formats

Pass `--html <path>` to generate a standalone interactive report, or `--json` for structured output containing the same analytical data:

```bash
doyaji compare "100_0=VOO:100" "80_20=VOO:80,VGIT:20" "60_40=VOO:60,VGIT:40" "40_60=VOO:40,VGIT:60" \
  --start 1991-11-01 --benchmark VOO --proxy VOO=SPY,VFINX --proxy VGIT=IEF,VFITX \
  --rolling 3,5,10 --html report.html
```

![Doyaji HTML tear-sheet report](docs/images/html-report.png)

Both HTML and JSON outputs include:

- **Returns & ratios**: total return, CAGR, TWRR, XIRR, Modified Dietz, Sharpe, Sortino, and Calmar (with automatic daily, weekly, or monthly annualization and optional `--rf` / `--real` adjustments)
- **Risk & benchmark**: MDD with recovery duration, top-5 drawdown episodes, volatility, VaR/CVaR (95%), win rates, profit factor, skew/kurtosis, beta, correlation, alpha, capture ratios, tracking error, and information ratio
- **Distributions & interactivity**: calendar-year and monthly returns, rolling N-year return statistics, asset correlation matrix, synchronized hover crosshairs, click-to-toggle strategy rows, and execution metadata (weights, rebalancing, fill mode, fees, turnover, warnings, and data provenance)

## Writing Strategies

### 1. Declarative TOML

Create a starter file with `doyaji init portfolio.toml` or write one directly (see [examples/all_weather.toml](examples/all_weather.toml)):

```toml
name = "all_weather"
start = "2007-01-01"
initial_capital = 100000
rebalance = "yearly"
benchmark = "SPY"

[weights]
VTI = 0.30
TLT = 0.40
IEF = 0.15
GLD = 0.075
DBC = 0.075

[proxies]
VTI = ["SPY"]
```

### 2. Target-weight function

Return a dictionary of target weights from a plain function to let `doyaji` handle rebalancing. Return `None` to hold current positions.

```python
from datetime import date

import doyaji


def trend_filter(ctx: doyaji.Context) -> dict[str, float] | None:
    prices = ctx.history("SPY", 200)
    if len(prices) < 200:
        return None
    return {"SPY": 1.0} if prices[-50:].mean() > prices[-200:].mean() else {"SGOV": 1.0}


result = doyaji.run(trend_filter, tickers=["SPY", "SGOV"], start=date(2015, 1, 1))
```

Run the same function directly from the CLI with `doyaji run ./trend.py:trend_filter --tickers SPY,SGOV`.

### 3. Order-level strategy class

Implement `on_bar(self, ctx)` to place explicit `ctx.buy(...)` and `ctx.sell(...)` orders (see [examples/halloween.py](examples/halloween.py)):

```python
import doyaji


class MonthlyDCA:
    tickers = ("VOO",)

    def __init__(self) -> None:
        self._last_month: tuple[int, int] | None = None

    def on_bar(self, ctx: doyaji.Context) -> None:
        month = (ctx.date.year, ctx.date.month)
        if self._last_month != month:
            shares = int(ctx.account.cash // ctx.price("VOO"))
            if shares > 0:
                ctx.buy("VOO", shares)
            self._last_month = month
```

### 4. Multi-account composite portfolio

Combine independent sub-strategies into a single portfolio using `Composite` (or `[sleeves.*]` in TOML):

```python
portfolio = doyaji.Composite(
    {
        "core": doyaji.Allocation({"VOO": 0.6, "VGIT": 0.4}, rebalance="quarterly"),
        "satellite": trend_filter,
    },
    weights={"core": 0.8, "satellite": 0.2},
    rebalance="none",
)
result = doyaji.run(portfolio, start=date(2015, 1, 1), benchmark="SPY")
```

## Using with AI Agents

This repository includes [SKILL.md](SKILL.md) so AI coding agents can run backtests through `doyaji` instead of writing ad-hoc scripts.

Install the skill with [skills](https://github.com/vercel-labs/skills):

```bash
npx skills add parksb/doyaji
```

When invoked by an agent:

- `--json` returns structured analytics without raw daily series (pass `--include series,trades` only when needed).
- `doyaji compare` and `doyaji sweep` evaluate multiple scenarios in a single call.
- `doyaji schema portfolio` and `doyaji schema result` expose input/output JSON schemas.
- `--dry-run` validates configurations and `--offline` runs against cached local data without network access.

## License

Doyaji is distributed under the [MIT](LICENSE).
