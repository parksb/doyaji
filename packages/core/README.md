# doyaji-core

Headless multi-asset portfolio and strategy backtesting engine for Python (`import doyaji`).

- Pluggable strategies: declarative `Allocation`, pure-function weight callbacks, custom `on_bar(ctx)` classes, and multi-account `Composite` portfolios.
- Look-ahead guarded `Context`, NumPy simulation loop, SQLite WAL incremental price cache, proxy-chain back-adjusting, FX conversion, and CPI deflation.
- Full analytics: `TWRR`, `CAGR`, `XIRR` (`pyxirr`), Modified Dietz, Top-5 drawdowns, `VaR`/`CVaR`, monthly/yearly returns, rolling N-year risk, and asset correlation matrix.

See the main repository for full documentation: https://github.com/parksb/doyaji
