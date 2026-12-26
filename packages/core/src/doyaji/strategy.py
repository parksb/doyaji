from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from doyaji.account import Account
from doyaji.models import Cadence, DoyajiError, Rebalance, Trade


class Context(Protocol):
    """Look-ahead guarded market and account view passed to strategies on each bar."""

    @property
    def date(self) -> datetime.date: ...

    @property
    def tickers(self) -> tuple[str, ...]: ...

    @property
    def account(self) -> Account: ...

    def price(self, ticker: str) -> float: ...

    def prices(self) -> dict[str, float]: ...

    def history(self, ticker: str, window: int | None = None) -> NDArray[np.float64]: ...

    def buy(self, ticker: str, shares: float) -> Trade | None: ...

    def sell(self, ticker: str, shares: float) -> Trade | None: ...

    def rebalance(self, target_weights: Mapping[str, float]) -> list[Trade]: ...

    def invest_cash(self, target_weights: Mapping[str, float]) -> list[Trade]: ...


@runtime_checkable
class Strategy(Protocol):
    """Pluggable backtest strategy invoked once per trading bar."""

    def on_bar(self, ctx: Context) -> None: ...


type WeightFn = Callable[[Context], Mapping[str, float] | None]


class Allocation:
    """Target-weight portfolio strategy supporting periodic and drift-band rebalancing."""

    def __init__(
        self,
        weights: Mapping[str, float],
        *,
        rebalance: Rebalance | str = Rebalance.QUARTERLY,
        drift_band: float | None = None,
        name: str = "allocation",
        normalize: bool = False,
    ) -> None:
        self.weights = _validate_weights(weights, normalize=normalize)
        self.rebalance = Rebalance(rebalance)
        self.drift_band = _validate_drift_band(drift_band)
        self.name = name
        self.tickers = tuple(self.weights.keys())
        self._last_date: datetime.date | None = None
        self._initialized = False

    def on_bar(self, ctx: Context) -> None:
        fresh_run = (
            not self._initialized
            or (self._last_date is not None and ctx.date <= self._last_date)
            or (len(ctx.account) == 0 and ctx.account.trade_count == 0)
        )
        if fresh_run:
            self._last_date = None
            self._initialized = False

        actual_weights = ctx.account.weights(ctx.prices()) if self.drift_band is not None else {}
        should_rebalance = not self._initialized or _should_rebalance(
            self._last_date,
            ctx.date,
            self.rebalance,
            self.drift_band,
            self.weights,
            actual_weights,
        )

        if should_rebalance:
            ctx.rebalance(self.weights)
            self._initialized = True
        elif ctx.account.has_deposit_on(ctx.date):
            ctx.invest_cash(self.weights)

        self._last_date = ctx.date


class Composite:
    """Multi-sleeve portfolio combining independent sub-strategies with target weights."""

    def __init__(
        self,
        sleeves: Mapping[str, Strategy | WeightFn],
        *,
        weights: Mapping[str, float] | None = None,
        rebalance: Rebalance | str = Rebalance.NONE,
        name: str = "composite",
        normalize: bool = False,
    ) -> None:
        if not sleeves:
            raise DoyajiError("EMPTY_SLEEVES", "Composite requires at least one sleeve strategy.")

        adapted = {
            label.strip(): adapt(strategy, name=label.strip())
            for label, strategy in sleeves.items()
        }
        if any(not label for label in adapted):
            raise DoyajiError("INVALID_SLEEVE", "Sleeve names cannot be blank.")

        raw_weights = (
            {label: 1.0 / len(adapted) for label in adapted}
            if weights is None
            else _validate_sleeve_weights(adapted, weights, normalize=normalize)
        )

        self.sleeves = adapted
        self.weights = raw_weights
        self.rebalance = Rebalance(rebalance)
        self.name = name
        self.tickers = _collect_sleeve_tickers(adapted)
        self.warmup_days = _collect_sleeve_warmup(adapted)

    def on_bar(self, ctx: Context) -> None:
        raise DoyajiError(
            "COMPOSITE_DIRECT_CALL",
            "Composite strategies must be executed via doyaji.run() or doyaji.compare().",
        )


def buy_and_hold(
    weights: Mapping[str, float],
    *,
    name: str = "buy_and_hold",
    normalize: bool = False,
) -> Allocation:
    """Create an Allocation strategy that invests once without further rebalancing."""
    return Allocation(weights, rebalance=Rebalance.NONE, name=name, normalize=normalize)


def adapt(
    strategy: Strategy | WeightFn,
    *,
    name: str | None = None,
    tickers: Sequence[str] = (),
    warmup_days: int | None = None,
) -> Strategy:
    """Normalize a Strategy object or plain weight-returning function into a Strategy."""
    if isinstance(strategy, Strategy):
        return strategy

    if callable(strategy):
        label = name or getattr(strategy, "__name__", "strategy")
        declared = tuple(t.strip().upper() for t in tickers if t.strip())
        resolved_warmup = (
            warmup_days if warmup_days is not None else int(getattr(strategy, "warmup_days", 0))
        )
        return _CallableStrategy(
            strategy,
            name=label,
            tickers=declared,
            warmup_days=max(0, resolved_warmup),
        )

    raise DoyajiError(
        "INVALID_STRATEGY",
        f"Expected a Strategy object or callable, got {type(strategy).__name__}.",
    )


def period_changed(
    prev: datetime.date | None,
    current: datetime.date,
    cadence: Rebalance | Cadence,
) -> bool:
    """Return True when current falls into a new calendar period relative to prev."""
    if prev is None or cadence is Rebalance.NONE:
        return False

    if cadence in (Rebalance.MONTHLY, Cadence.MONTHLY):
        return (current.year, current.month) != (prev.year, prev.month)

    if cadence in (Rebalance.QUARTERLY, Cadence.QUARTERLY):
        return (current.year, (current.month - 1) // 3) != (prev.year, (prev.month - 1) // 3)

    if cadence in (Rebalance.YEARLY, Cadence.YEARLY):
        return current.year != prev.year

    return False


class _CallableStrategy:
    def __init__(
        self,
        fn: WeightFn,
        *,
        name: str,
        tickers: tuple[str, ...],
        warmup_days: int = 0,
    ) -> None:
        self._fn = fn
        self.name = name
        self.tickers = tickers
        self.warmup_days = warmup_days

    def on_bar(self, ctx: Context) -> None:
        target = self._fn(ctx)
        if target is not None:
            ctx.rebalance(target)


def _should_rebalance(
    prev_date: datetime.date | None,
    current_date: datetime.date,
    rebalance: Rebalance,
    drift_band: float | None,
    target_weights: Mapping[str, float],
    actual_weights: Mapping[str, float],
) -> bool:
    if period_changed(prev_date, current_date, rebalance):
        return True

    if drift_band is None:
        return False

    return _max_drift(target_weights, actual_weights) >= drift_band


def _max_drift(
    target_weights: Mapping[str, float],
    actual_weights: Mapping[str, float],
) -> float:
    keys = set(target_weights.keys()) | set(actual_weights.keys())
    if not keys:
        return 0.0
    return max(abs(actual_weights.get(k, 0.0) - target_weights.get(k, 0.0)) for k in keys)


def _validate_weights(weights: Mapping[str, float], *, normalize: bool) -> dict[str, float]:
    if not weights:
        raise DoyajiError("EMPTY_WEIGHTS", "Allocation weights cannot be empty.")

    cleaned: dict[str, float] = {}
    for raw_ticker, value in weights.items():
        ticker = raw_ticker.strip().upper()
        if not ticker:
            raise DoyajiError("INVALID_TICKER", "Ticker symbol cannot be blank.")
        if value < 0:
            raise DoyajiError("NEGATIVE_WEIGHT", f"Weight for '{ticker}' must be non-negative.")
        if value > 0:
            cleaned[ticker] = cleaned.get(ticker, 0.0) + float(value)

    total = sum(cleaned.values())
    if total <= 0:
        raise DoyajiError("ZERO_WEIGHTS", "At least one ticker must have a positive weight.")
    if normalize:
        return {k: v / total for k, v in cleaned.items()}
    if total > 1.0 + 1e-6:
        raise DoyajiError(
            "WEIGHTS_EXCEED_ONE",
            f"Weights sum to {total:.4f}, which exceeds 1.0.",
            hint="Pass normalize=True or adjust weights so their sum is <= 1.0.",
        )
    return cleaned


def _validate_drift_band(drift_band: float | None) -> float | None:
    if drift_band is not None and not (0.0 < drift_band < 1.0):
        raise DoyajiError(
            "INVALID_DRIFT_BAND",
            f"drift_band must be between 0 and 1 (got {drift_band}).",
        )
    return drift_band


def _validate_sleeve_weights(
    sleeves: Mapping[str, Strategy],
    weights: Mapping[str, float],
    *,
    normalize: bool,
) -> dict[str, float]:
    unknown = set(weights.keys()) - set(sleeves.keys())
    if unknown:
        raise DoyajiError(
            "UNKNOWN_SLEEVE",
            f"Weight specified for unknown sleeve(s): {', '.join(sorted(unknown))}.",
        )

    cleaned: dict[str, float] = {}
    for label in sleeves:
        val = float(weights.get(label, 0.0))
        if val < 0:
            raise DoyajiError("NEGATIVE_WEIGHT", f"Weight for sleeve '{label}' must be >= 0.")
        cleaned[label] = val

    total = sum(cleaned.values())
    if total <= 0:
        raise DoyajiError("ZERO_WEIGHTS", "At least one sleeve must have a positive weight.")
    if normalize:
        return {k: v / total for k, v in cleaned.items()}
    if abs(total - 1.0) > 1e-6 and total > 1.0 + 1e-6:
        raise DoyajiError(
            "WEIGHTS_EXCEED_ONE",
            f"Sleeve weights sum to {total:.4f}, which exceeds 1.0.",
            hint="Pass normalize=True or adjust sleeve weights to sum to <= 1.0.",
        )
    return cleaned


def _collect_sleeve_tickers(sleeves: Mapping[str, Strategy]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for strat in sleeves.values():
        for raw in getattr(strat, "tickers", ()):
            ticker = str(raw).strip().upper()
            if ticker and ticker not in seen:
                seen.add(ticker)
                ordered.append(ticker)
    return tuple(ordered)


def _collect_sleeve_warmup(sleeves: Mapping[str, Strategy]) -> int:
    return max(
        (max(0, int(getattr(strat, "warmup_days", 0) or 0)) for strat in sleeves.values()),
        default=0,
    )
