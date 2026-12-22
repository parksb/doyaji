from collections.abc import Mapping
from datetime import date

import numpy as np
from numpy.typing import NDArray

from doyaji.account import Account
from doyaji.models import Rebalance, Trade
from doyaji.strategy import Allocation, Context, adapt, buy_and_hold, period_changed


class StubContext:
    def __init__(self, day: date, price_map: dict[str, float], account: Account) -> None:
        self._date = day
        self._prices = price_map
        self._account = account
        self.rebalance_calls: list[dict[str, float]] = []

    @property
    def date(self) -> date:
        return self._date

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(self._prices.keys())

    @property
    def account(self) -> Account:
        return self._account

    def price(self, ticker: str) -> float:
        return self._prices[ticker]

    def prices(self) -> dict[str, float]:
        return dict(self._prices)

    def history(self, ticker: str, window: int | None = None) -> NDArray[np.float64]:
        return np.array([self._prices[ticker]], dtype=np.float64)

    def buy(self, ticker: str, shares: float) -> Trade:
        return self._account.buy(ticker, self._prices[ticker], shares, on=self._date)

    def sell(self, ticker: str, shares: float) -> Trade:
        return self._account.sell(ticker, self._prices[ticker], shares, on=self._date)

    def rebalance(self, target_weights: Mapping[str, float]) -> list[Trade]:
        self.rebalance_calls.append(dict(target_weights))
        return self._account.rebalance(target_weights, self._prices, on=self._date)

    def invest_cash(self, target_weights: Mapping[str, float]) -> list[Trade]:
        return self._account.invest_cash(target_weights, self._prices, on=self._date)


def test_period_changed_detects_month_quarter_year() -> None:
    assert period_changed(date(2024, 1, 31), date(2024, 2, 1), Rebalance.MONTHLY)
    assert not period_changed(date(2024, 1, 2), date(2024, 1, 31), Rebalance.MONTHLY)
    assert period_changed(date(2024, 3, 29), date(2024, 4, 1), Rebalance.QUARTERLY)
    assert not period_changed(date(2024, 1, 31), date(2024, 2, 1), Rebalance.QUARTERLY)
    assert period_changed(date(2024, 12, 31), date(2025, 1, 2), Rebalance.YEARLY)
    assert not period_changed(date(2024, 12, 31), date(2025, 1, 2), Rebalance.NONE)


def test_allocation_rebalances_on_schedule_and_drift_band() -> None:
    account = Account(10_000.0)
    strategy = Allocation({"VOO": 0.5, "VGIT": 0.5}, rebalance=Rebalance.NONE, drift_band=0.05)

    ctx1 = StubContext(date(2024, 1, 2), {"VOO": 100.0, "VGIT": 100.0}, account)
    strategy.on_bar(ctx1)
    assert len(ctx1.rebalance_calls) == 1

    ctx2 = StubContext(date(2024, 1, 3), {"VOO": 105.0, "VGIT": 100.0}, account)
    strategy.on_bar(ctx2)
    assert len(ctx2.rebalance_calls) == 0

    ctx3 = StubContext(date(2024, 1, 4), {"VOO": 130.0, "VGIT": 100.0}, account)
    strategy.on_bar(ctx3)
    assert len(ctx3.rebalance_calls) == 1


def test_adapt_wraps_plain_weight_function() -> None:
    def fifty_fifty(ctx: Context) -> dict[str, float]:
        return {"VOO": 0.5, "VGIT": 0.5}

    account = Account(1_000.0)
    wrapped = adapt(fifty_fifty, tickers=["VOO", "VGIT"])
    ctx = StubContext(date(2024, 1, 2), {"VOO": 100.0, "VGIT": 50.0}, account)
    wrapped.on_bar(ctx)

    assert len(ctx.rebalance_calls) == 1
    assert buy_and_hold({"VOO": 1.0}).rebalance is Rebalance.NONE
