from __future__ import annotations

import doyaji


def _sma_200(ctx: doyaji.Context) -> dict[str, float] | None:
    prices = ctx.history("SPY", 200)
    if len(prices) < 200:
        return None
    return {"SPY": 1.0} if float(prices[-1]) > float(prices.mean()) else {"IEF": 1.0}


def _golden_cross(ctx: doyaji.Context) -> dict[str, float] | None:
    prices = ctx.history("SPY", 200)
    if len(prices) < 200:
        return None
    return {"SPY": 1.0} if float(prices[-50:].mean()) > float(prices.mean()) else {"IEF": 1.0}


sma_200 = doyaji.adapt(_sma_200, name="sma_200", tickers=("SPY", "IEF"), warmup_days=200)
golden_cross = doyaji.adapt(
    _golden_cross,
    name="golden_cross",
    tickers=("SPY", "IEF"),
    warmup_days=200,
)
