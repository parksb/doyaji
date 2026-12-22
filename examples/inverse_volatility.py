from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

import doyaji


class InverseVolatility:
    """Weight assets inversely to their trailing realized volatility on a monthly schedule."""

    name = "inverse_volatility"
    tickers: tuple[str, ...] = ("SPY", "TLT", "GLD", "DBC")
    warmup_days: int = 61

    def __init__(
        self,
        tickers: Sequence[str] = ("SPY", "TLT", "GLD", "DBC"),
        *,
        lookback: int = 60,
    ) -> None:
        self.tickers = tuple(t.strip().upper() for t in tickers if t.strip())
        self.lookback = lookback
        self.warmup_days = lookback + 1
        self._last_month: tuple[int, int] | None = None

    def on_bar(self, ctx: doyaji.Context) -> None:
        current_month = (ctx.date.year, ctx.date.month)
        if self._last_month == current_month:
            return

        required = self.lookback + 1
        vols: dict[str, float] = {}
        for ticker in self.tickers:
            prices = ctx.history(ticker, required)
            if len(prices) < required:
                return
            vols[ticker] = _realized_volatility(prices)

        ctx.rebalance(_inverse_vol_weights(vols))
        self._last_month = current_month


def _realized_volatility(prices: NDArray[np.float64]) -> float:
    returns = np.diff(prices) / prices[:-1]
    return float(np.std(returns, ddof=1))


def _inverse_vol_weights(vols: dict[str, float]) -> dict[str, float]:
    positive = {ticker: 1.0 / vol for ticker, vol in vols.items() if vol > 0.0}
    if not positive:
        equal = 1.0 / len(vols)
        return dict.fromkeys(vols, equal)

    total = sum(positive.values())
    return {ticker: score / total for ticker, score in positive.items()}
