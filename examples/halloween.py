from __future__ import annotations

import datetime

import doyaji


class Halloween:
    """Buy fixed shares at each new month and trim one share near month-end."""

    name = "halloween"
    tickers = ("IVV",)

    def __init__(self, ticker: str = "IVV", buy_shares: int = 10, sell_shares: int = 1) -> None:
        self.ticker = ticker.upper()
        self.tickers = (self.ticker,)
        self.buy_shares = buy_shares
        self.sell_shares = sell_shares
        self._last_month: tuple[int, int] | None = None

    def on_bar(self, ctx: doyaji.Context) -> None:
        if ctx.date.day >= 28 and self.ticker in ctx.account:
            held = ctx.account[self.ticker].shares
            if held >= self.sell_shares:
                ctx.sell(self.ticker, self.sell_shares)

        current_month = (ctx.date.year, ctx.date.month)
        if self._last_month != current_month:
            cost = ctx.price(self.ticker) * self.buy_shares
            if ctx.account.cash >= cost:
                ctx.buy(self.ticker, self.buy_shares)
                self._last_month = current_month


def demo() -> doyaji.Result:
    return doyaji.run(
        Halloween(),
        start=datetime.date(2024, 1, 1),
        end=datetime.date(2025, 1, 1),
        initial_capital=90_000.0,
        fractional=False,
    )
