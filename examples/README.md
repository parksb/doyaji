# Examples

Runnable portfolio configurations and custom strategies demonstrating `doyaji`'s TOML and Python interfaces. Each report preview compares the strategy against `S&P 500` (`SPY`) over the same window; click any image to open it at full resolution.

## Declarative Portfolios (TOML)

| Strategy | Demonstrates | Report |
| --- | --- | --- |
| **[all_weather.toml](all_weather.toml)**<br>Ray Dalio All Weather (`30/40/15/7.5/7.5`) | Yearly rebalancing, ticker proxies | <img src="images/all_weather.png" alt="All Weather backtest report" width="420"> |
| **[permanent_portfolio.toml](permanent_portfolio.toml)**<br>Harry Browne Permanent Portfolio (`25/25/25/25`) | Tolerance-band rebalancing (`drift_band = 0.10`) | <img src="images/permanent_portfolio.png" alt="Permanent Portfolio backtest report" width="420"> |
| **[three_fund_dca.toml](three_fund_dca.toml)**<br>Bogleheads Three-Fund (`60/20/20`) | Monthly DCA (`[contribution]`), fees & slippage | <img src="images/three_fund_dca.png" alt="Three-Fund DCA backtest report" width="420"> |
| **[core_satellite.toml](core_satellite.toml)**<br>80% All Weather + 20% Dual Momentum | Multi-sleeve `[sleeves.*]` composite (TOML + Python) | <img src="images/core_satellite.png" alt="Core-Satellite backtest report" width="420"> |

## Scriptable Strategies (Python)

| Strategy | Demonstrates | Report |
| --- | --- | --- |
| **[trend_filter.py](trend_filter.py)** (`sma_200`)<br>200-day SMA trend filter (`SPY` / `IEF`) | Pure target-weight function (`WeightFn`) | <img src="images/sma_200.png" alt="200-day SMA trend filter backtest report" width="420"> |
| **[trend_filter.py](trend_filter.py)** (`golden_cross`)<br>50/200-day SMA crossover (`SPY` / `IEF`) | Pure target-weight function (`WeightFn`) | <img src="images/golden_cross.png" alt="Golden Cross backtest report" width="420"> |
| **[dual_momentum.py](dual_momentum.py)** (`DualMomentum`)<br>Global Equities Momentum (`SPY` / `EFA` / `SHY` / `AGG`) | Monthly multi-asset lookback with `ctx.history()` | <img src="images/dual_momentum.png" alt="Dual Momentum backtest report" width="420"> |
| **[inverse_volatility.py](inverse_volatility.py)** (`InverseVolatility`)<br>60-day inverse-volatility risk parity (`SPY` / `TLT` / `GLD` / `DBC`) | Dynamic continuous weights via NumPy | <img src="images/inverse_volatility.png" alt="Inverse Volatility backtest report" width="420"> |
| **[rsi_mean_reversion.py](rsi_mean_reversion.py)** (`RsiMeanReversion`)<br>Short-term RSI(2) pullback above 200-day SMA (`SPY`) | Event-driven entry and exit to cash (`ctx.rebalance({})`) | <img src="images/rsi_mean_reversion.png" alt="RSI Mean Reversion backtest report" width="420"> |
| **[halloween.py](halloween.py)** (`Halloween`)<br>Fixed-share monthly buy with month-end trim (`IVV`) | Explicit `ctx.buy()` / `ctx.sell()`, integer shares | <img src="images/halloween.png" alt="Halloween strategy backtest report" width="420"> |

## Usage

Run any example from the repository root:

```bash
# Declarative TOML portfolios
doyaji run examples/all_weather.toml
doyaji run examples/permanent_portfolio.toml
doyaji run examples/three_fund_dca.toml
doyaji run examples/core_satellite.toml --start 2008-01-01 --benchmark SPY

# Pure weight functions (pass tickers explicitly)
doyaji run examples/trend_filter.py:sma_200 --tickers SPY,IEF --start 2010-01-01 --benchmark SPY
doyaji run examples/trend_filter.py:golden_cross --tickers SPY,IEF --start 2010-01-01 --benchmark SPY

# Stateful strategy classes
doyaji run examples/dual_momentum.py:DualMomentum --start 2008-01-01 --benchmark SPY
doyaji run examples/inverse_volatility.py:InverseVolatility --start 2008-01-01 --benchmark SPY
doyaji run examples/rsi_mean_reversion.py:RsiMeanReversion --start 2010-01-01 --benchmark SPY
doyaji run examples/halloween.py:Halloween --start 2020-01-01 --integer --benchmark SPY
```

Compare multiple strategies on the same historical window:

```bash
doyaji compare \
  examples/all_weather.toml \
  examples/permanent_portfolio.toml \
  examples/dual_momentum.py:DualMomentum \
  examples/inverse_volatility.py:InverseVolatility \
  examples/core_satellite.toml \
  --start 2008-01-01 --benchmark SPY --rolling 3,5
```
