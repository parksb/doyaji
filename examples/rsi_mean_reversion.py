from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import doyaji


class RsiMeanReversion:
    """Buy oversold RSI pullbacks above the 200-day SMA and exit to cash on rebounds."""

    name = "rsi_mean_reversion"
    tickers = ("SPY",)
    warmup_days: int = 200

    def __init__(
        self,
        ticker: str = "SPY",
        *,
        rsi_period: int = 2,
        trend_window: int = 200,
        entry_rsi: float = 10.0,
        exit_rsi: float = 70.0,
    ) -> None:
        self.ticker = ticker.upper()
        self.tickers = (self.ticker,)
        self.rsi_period = rsi_period
        self.trend_window = trend_window
        self.entry_rsi = entry_rsi
        self.exit_rsi = exit_rsi
        self.warmup_days = max(self.trend_window, self.rsi_period + 1)

    def on_bar(self, ctx: doyaji.Context) -> None:
        window = max(self.trend_window, self.rsi_period + 1)
        prices = ctx.history(self.ticker, window)
        if len(prices) < window:
            return

        price = float(prices[-1])
        trend = float(prices[-self.trend_window :].mean())
        rsi = _rsi(prices[-(self.rsi_period + 1) :])
        holding = self.ticker in ctx.account

        if not holding and price > trend and rsi <= self.entry_rsi:
            ctx.rebalance({self.ticker: 1.0})
        elif holding and (rsi >= self.exit_rsi or price < trend):
            ctx.rebalance({})


def _rsi(prices: NDArray[np.float64]) -> float:
    deltas = np.diff(prices)
    avg_gain = float(np.maximum(deltas, 0.0).mean())
    avg_loss = float(np.maximum(-deltas, 0.0).mean())
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))
