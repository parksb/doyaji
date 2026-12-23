from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any, Literal

import msgspec
import numpy as np
from numpy.typing import NDArray


class DoyajiError(Exception):
    """Structured domain error with an error code and optional remediation hint."""

    def __init__(self, code: str, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint is not None:
            payload["hint"] = self.hint
        return {"error": payload}


class Rebalance(StrEnum):
    NONE = "none"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"


class Cadence(StrEnum):
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"


class Execution(StrEnum):
    CLOSE = "close"
    NEXT_CLOSE = "next_close"


class Frequency(StrEnum):
    AUTO = "auto"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"


class Calendar(StrEnum):
    UNION = "union"
    INTERSECTION = "intersection"
    BENCHMARK = "benchmark"


class Contribution(msgspec.Struct, frozen=True):
    """Recurring cash contribution or withdrawal schedule."""

    amount: float
    cadence: Cadence = Cadence.MONTHLY


class PortfolioSpec(msgspec.Struct, frozen=True, kw_only=True):
    """Declarative portfolio allocation specification."""

    weights: dict[str, float]
    name: str = "portfolio"
    start: date | None = None
    end: date | None = None
    initial_capital: float = 100_000.0
    rebalance: Rebalance = Rebalance.QUARTERLY
    drift_band: float | None = None
    fractional: bool = True
    fee_bps: float = 0.0
    slippage_bps: float = 0.0
    execution: Execution = Execution.CLOSE
    cash_yield: float | str = 0.0
    contribution: Contribution | None = None
    benchmark: str | None = None
    currency: str | None = None
    asset_currencies: dict[str, str] = msgspec.field(default_factory=dict)
    proxies: dict[str, list[str]] = msgspec.field(default_factory=dict)

    def validated(self, *, normalize: bool = False) -> PortfolioSpec:
        """Return a validated copy, optionally normalizing positive weights to sum to 1."""
        cleaned = _clean_weights(self.weights, normalize=normalize)
        _validate_scalars(self)
        cleaned_ccys = _clean_asset_currencies(self.asset_currencies)
        resolved_ccy = self.currency.strip().upper() if self.currency else None
        return msgspec.structs.replace(
            self,
            weights=cleaned,
            currency=resolved_ccy or None,
            asset_currencies=cleaned_ccys,
            benchmark=self.benchmark.strip().upper() if self.benchmark else None,
        )


class Position(msgspec.Struct, frozen=True):
    ticker: str
    shares: float
    avg_cost: float


class Trade(msgspec.Struct, frozen=True):
    date: date
    ticker: str
    side: Literal["buy", "sell"]
    shares: float
    price: float
    fee: float = 0.0


class Cashflow(msgspec.Struct, frozen=True):
    date: date
    amount: float


@dataclass(frozen=True, slots=True)
class PriceFrame:
    """Aligned price matrix backed by contiguous NumPy arrays."""

    dates: tuple[date, ...]
    tickers: tuple[str, ...]
    prices: NDArray[np.float64]
    provenance: dict[str, tuple[str, ...]] = field(default_factory=dict)
    currency: str | None = None
    warnings: tuple[str, ...] = ()

    def index_of(self, ticker: str) -> int:
        try:
            return self.tickers.index(ticker)
        except ValueError as err:
            raise DoyajiError(
                "UNKNOWN_TICKER",
                f"Ticker '{ticker}' is not loaded in price frame.",
                hint=f"Available tickers: {', '.join(self.tickers)}",
            ) from err

    def series(self, ticker: str) -> NDArray[np.float64]:
        return self.prices[:, self.index_of(ticker)]

    def __len__(self) -> int:
        return len(self.dates)


class Drawdown(msgspec.Struct, frozen=True):
    depth: float
    peak: date
    trough: date
    recovery: date | None = None
    recovery_days: int | None = None


class RollingStats(msgspec.Struct, frozen=True):
    years: int
    windows: int
    min_cagr: float
    median_cagr: float
    p10_cagr: float
    loss_prob: float


class ExecutionStats(msgspec.Struct, frozen=True):
    """Strategy configuration and trading activity metadata for reproducibility."""

    trade_count: int
    total_fees: float
    annual_turnover: float
    fee_bps: float
    slippage_bps: float
    fractional: bool
    rebalance: str | None = None
    drift_band: float | None = None
    execution: str = "close"
    warmup_days: int = 0
    risk_free_rate: str | None = None
    cash_yield: str | None = None
    target_weights: dict[str, float] = msgspec.field(default_factory=dict)


class Summary(msgspec.Struct, frozen=True):
    total_return: float
    cagr: float
    twrr: float
    xirr: float | None
    dietz: float
    mdd: Drawdown
    volatility: float
    sharpe: float
    sortino: float
    bar_frequency: str = "daily"
    calmar: float | None = None
    var_95: float = 0.0
    cvar_95: float = 0.0
    time_in_market: float = 1.0
    daily_win_rate: float = 0.0
    monthly_win_rate: float = 0.0
    yearly_win_rate: float = 0.0
    best_day: float | None = None
    worst_day: float | None = None
    best_month: float | None = None
    worst_month: float | None = None
    best_year: float | None = None
    worst_year: float | None = None
    avg_drawdown: float = 0.0
    avg_drawdown_days: float = 0.0
    longest_drawdown_days: int = 0
    profit_factor: float | None = None
    payoff_ratio: float | None = None
    skew: float | None = None
    kurtosis: float | None = None
    beta: float | None = None
    correlation: float | None = None
    alpha: float | None = None
    tracking_error: float | None = None
    information_ratio: float | None = None
    upside_capture: float | None = None
    downside_capture: float | None = None
    top_drawdowns: list[Drawdown] = msgspec.field(default_factory=list)
    yearly: dict[str, float] = msgspec.field(default_factory=dict)
    monthly: dict[str, float] = msgspec.field(default_factory=dict)
    rolling: dict[str, RollingStats] = msgspec.field(default_factory=dict)


class SeriesPoint(msgspec.Struct, frozen=True):
    date: date
    equity: float
    nav: float
    drawdown: float


class Result(msgspec.Struct, frozen=True):
    """Completed backtest output with summary metrics and optional detailed series."""

    name: str
    start: date
    end: date
    days: int
    currency: str
    initial_capital: float
    final_equity: float
    net_contributed: float
    summary: Summary
    real: bool = False
    benchmark: str | None = None
    execution: ExecutionStats | None = None
    correlations: dict[str, dict[str, float]] = msgspec.field(default_factory=dict)
    provenance: dict[str, list[str]] = msgspec.field(default_factory=dict)
    warnings: list[str] = msgspec.field(default_factory=list)
    series: list[SeriesPoint] = msgspec.field(default_factory=list)
    trades: list[Trade] = msgspec.field(default_factory=list)

    def compact(self, *, include_series: bool = False, include_trades: bool = False) -> Result:
        """Return a token-efficient copy omitting series and trades unless requested."""
        return msgspec.structs.replace(
            self,
            series=self.series if include_series else [],
            trades=self.trades if include_trades else [],
        )

    def to_dataframe(self) -> Any:
        """Convert the daily equity curve to a pandas DataFrame (lazy-imports pandas)."""
        try:
            import pandas as pd
        except ImportError as err:
            raise DoyajiError(
                "MISSING_OPTIONAL_DEPENDENCY",
                "pandas is required for to_dataframe().",
                hint="Install with: uv add 'doyaji-core[pandas]'",
            ) from err

        rows = [
            {
                "date": p.date,
                "equity": p.equity,
                "nav": p.nav,
                "drawdown": p.drawdown,
            }
            for p in self.series
        ]
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame.set_index("date")
        return frame


class Comparison(msgspec.Struct, frozen=True):
    """Side-by-side backtest comparison across multiple strategies."""

    start: date
    end: date
    days: int
    currency: str
    results: list[Result]
    real: bool = False
    benchmark: str | None = None
    correlations: dict[str, dict[str, float]] = msgspec.field(default_factory=dict)

    def compact(self, *, include_series: bool = False, include_trades: bool = False) -> Comparison:
        """Return a token-efficient copy of all compared results."""
        return msgspec.structs.replace(
            self,
            results=[
                r.compact(include_series=include_series, include_trades=include_trades)
                for r in self.results
            ],
        )


def schema_for(kind: Literal["portfolio", "result", "comparison"]) -> dict[str, Any]:
    """Return the JSON Schema dictionary for a public doyaji structure."""
    mapping: dict[str, type[msgspec.Struct]] = {
        "portfolio": PortfolioSpec,
        "result": Result,
        "comparison": Comparison,
    }
    return msgspec.json.schema(mapping[kind])


def _clean_weights(weights: dict[str, float], *, normalize: bool) -> dict[str, float]:
    if not weights:
        raise DoyajiError(
            "EMPTY_WEIGHTS",
            "Portfolio weights cannot be empty.",
            hint="Provide at least one ticker and positive weight, e.g. VOO:60,VGIT:40.",
        )

    cleaned: dict[str, float] = {}
    for raw_ticker, weight in weights.items():
        ticker = raw_ticker.strip().upper()
        if not ticker:
            raise DoyajiError("INVALID_TICKER", "Ticker symbol cannot be blank.")
        if weight < 0:
            raise DoyajiError(
                "NEGATIVE_WEIGHT",
                f"Weight for '{ticker}' must be non-negative (got {weight}).",
            )
        if weight > 0:
            cleaned[ticker] = cleaned.get(ticker, 0.0) + float(weight)

    total = sum(cleaned.values())
    if total <= 0:
        raise DoyajiError(
            "ZERO_WEIGHTS",
            "At least one ticker must have a positive weight.",
        )

    if normalize:
        return {k: v / total for k, v in cleaned.items()}

    if total > 1.0 + 1e-6:
        raise DoyajiError(
            "WEIGHTS_EXCEED_ONE",
            f"Weights sum to {total:.4f}, which exceeds 1.0.",
            hint="Pass --normalize or adjust weights so their sum is <= 1.0.",
        )

    return cleaned


def _validate_scalars(spec: PortfolioSpec) -> None:
    if spec.initial_capital <= 0:
        raise DoyajiError(
            "INVALID_CAPITAL",
            f"initial_capital must be positive (got {spec.initial_capital}).",
        )

    if spec.start and spec.end and spec.start >= spec.end:
        raise DoyajiError(
            "INVALID_DATE_RANGE",
            f"start ({spec.start}) must be earlier than end ({spec.end}).",
        )

    if spec.drift_band is not None and not (0.0 < spec.drift_band < 1.0):
        raise DoyajiError(
            "INVALID_DRIFT_BAND",
            f"drift_band must be between 0 and 1 (got {spec.drift_band}).",
        )

    if spec.fee_bps < 0 or spec.slippage_bps < 0:
        raise DoyajiError(
            "INVALID_COST",
            "fee_bps and slippage_bps must be non-negative.",
        )


def _clean_asset_currencies(mapping: dict[str, str]) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    for raw_ticker, raw_ccy in mapping.items():
        ticker = raw_ticker.strip().upper()
        ccy = raw_ccy.strip().upper()
        if not ticker or not ccy:
            raise DoyajiError(
                "INVALID_CURRENCY",
                "Asset currency mapping requires non-empty ticker and currency "
                f"(got '{raw_ticker}={raw_ccy}').",
            )
        cleaned[ticker] = ccy
    return cleaned
