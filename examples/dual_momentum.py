from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import doyaji


class DualMomentum:
    """Rotate between US equities, international equities, and bonds via 12-month dual momentum."""

    name = "dual_momentum"
    tickers: tuple[str, ...] = ("SPY", "EFA", "SHY", "AGG")
    warmup_days: int = 252

    def __init__(
        self,
        *,
        equity_us: str = "SPY",
        equity_intl: str = "EFA",
        cash: str = "SHY",
        bond: str = "AGG",
        lookback: int = 252,
    ) -> None:
        self.equity_us = equity_us.upper()
        self.equity_intl = equity_intl.upper()
        self.cash = cash.upper()
        self.bond = bond.upper()
        self.lookback = lookback
        self.warmup_days = lookback
        self.tickers = tuple(
            dict.fromkeys((self.equity_us, self.equity_intl, self.cash, self.bond))
        )
        self._last_month: tuple[int, int] | None = None

    def on_bar(self, ctx: doyaji.Context) -> None:
        current_month = (ctx.date.year, ctx.date.month)
        if self._last_month == current_month:
            return

        us_prices = ctx.history(self.equity_us, self.lookback)
        intl_prices = ctx.history(self.equity_intl, self.lookback)
        cash_prices = ctx.history(self.cash, self.lookback)
        if min(len(us_prices), len(intl_prices), len(cash_prices)) < self.lookback:
            return

        us_return = _trailing_return(us_prices)
        intl_return = _trailing_return(intl_prices)
        cash_return = _trailing_return(cash_prices)

        if us_return <= cash_return:
            target = self.bond
        else:
            target = self.equity_us if us_return >= intl_return else self.equity_intl

        ctx.rebalance({target: 1.0})
        self._last_month = current_month


def _trailing_return(prices: NDArray[np.float64]) -> float:
    return float(prices[-1] / prices[0] - 1.0)
