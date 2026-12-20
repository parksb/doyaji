from __future__ import annotations

import doyaji


def sma_200(ctx: doyaji.Context) -> dict[str, float] | None:
    """Hold SPY above its 200-day moving average, otherwise rotate to IEF."""
    prices = ctx.history("SPY", 200)
    if len(prices) < 200:
        return None
    return {"SPY": 1.0} if float(prices[-1]) > float(prices.mean()) else {"IEF": 1.0}


def golden_cross(ctx: doyaji.Context) -> dict[str, float] | None:
    """Hold SPY when the 50-day SMA exceeds the 200-day SMA, otherwise rotate to IEF."""
    prices = ctx.history("SPY", 200)
    if len(prices) < 200:
        return None
    return {"SPY": 1.0} if float(prices[-50:].mean()) > float(prices.mean()) else {"IEF": 1.0}
