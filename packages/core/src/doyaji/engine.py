from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from doyaji.account import Account
from doyaji.metrics import asset_correlations, compute_drawdown_series, compute_nav, summarize
from doyaji.models import (
    Cashflow,
    Contribution,
    DoyajiError,
    ExecutionStats,
    PriceFrame,
    Result,
    SeriesPoint,
    Trade,
)
from doyaji.strategy import Allocation, Composite, Strategy, period_changed


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Resolved execution parameters for a single backtest run."""

    name: str
    strategy: Strategy
    tickers: tuple[str, ...]
    proxies: dict[str, tuple[str, ...]]
    start: datetime.date
    end: datetime.date
    initial_capital: float
    fractional: bool
    fee_bps: float
    slippage_bps: float
    contribution: Contribution | None
    benchmark: str | None
    currency: str


def simulate(
    cfg: RunConfig,
    frame: PriceFrame,
    *,
    rolling_years: Sequence[int],
    risk_free_rate: float,
    benchmark_override: str | None = None,
    fx_ticker: str | None = None,
    cpi_ticker: str | None = None,
) -> Result:
    """Execute a resolved strategy over an aligned PriceFrame and return a full Result."""
    n = len(frame)
    if n < 2:
        raise DoyajiError(
            "INSUFFICIENT_DATA",
            f"Need at least 2 trading days to run a backtest (got {n}).",
        )

    if isinstance(cfg.strategy, Composite):
        equity, trades, cashflows, time_in_market = _run_composite_loop(cfg, cfg.strategy, frame)
    else:
        equity, trades, cashflows, time_in_market = _run_single_loop(cfg, cfg.strategy, frame)

    active_benchmark = benchmark_override or cfg.benchmark
    bench_prices = (
        frame.series(active_benchmark).copy()
        if active_benchmark and active_benchmark in frame.tickers
        else None
    )

    scale = _series_scale(frame, fx_ticker=fx_ticker, cpi_ticker=cpi_ticker)
    scaled_equity = equity * scale
    scaled_initial = cfg.initial_capital * float(scale[0])
    scaled_cashflows = _scale_cashflows(cashflows, frame.dates, scale)
    scaled_bench = bench_prices * scale if bench_prices is not None else None

    nav = compute_nav(frame.dates, scaled_equity, scaled_cashflows)
    drawdowns = compute_drawdown_series(nav)
    summary = summarize(
        frame.dates,
        scaled_equity,
        scaled_initial,
        scaled_cashflows,
        nav=nav,
        benchmark_prices=scaled_bench,
        risk_free_rate=risk_free_rate,
        rolling_years=rolling_years,
        time_in_market=time_in_market,
    )

    series = [
        SeriesPoint(
            date=frame.dates[i],
            equity=float(scaled_equity[i]),
            nav=float(nav[i]),
            drawdown=float(drawdowns[i]),
        )
        for i in range(n)
    ]

    net_contributed = scaled_initial + sum(cf.amount for cf in scaled_cashflows)
    provenance = {k: list(v) for k, v in frame.provenance.items()}
    execution = _execution_stats(cfg, trades, equity, frame.dates)
    asset_tickers = asset_only_tickers(frame.tickers, fx_ticker, cpi_ticker)
    corr_matrix = asset_correlations(frame, asset_tickers)

    return Result(
        name=cfg.name,
        start=frame.dates[0],
        end=frame.dates[-1],
        days=(frame.dates[-1] - frame.dates[0]).days,
        currency=cfg.currency,
        real=cpi_ticker is not None,
        initial_capital=scaled_initial,
        final_equity=float(scaled_equity[-1]),
        net_contributed=float(net_contributed),
        benchmark=active_benchmark,
        execution=execution,
        correlations=corr_matrix,
        summary=summary,
        provenance=provenance,
        series=series,
        trades=trades,
    )


def asset_only_tickers(
    frame_tickers: Sequence[str],
    fx_ticker: str | None,
    cpi_ticker: str | None,
) -> tuple[str, ...]:
    """Filter out auxiliary FX and CPI tickers from a PriceFrame ticker list."""
    excluded = {t for t in (fx_ticker, cpi_ticker) if t}
    return tuple(t for t in frame_tickers if t not in excluded)


class _BarContext:
    def __init__(self, frame: PriceFrame, account: Account) -> None:
        self._frame = frame
        self._account = account
        self._index = 0
        self._ticker_col = {ticker: i for i, ticker in enumerate(frame.tickers)}

    def advance(self, index: int) -> None:
        self._index = index

    @property
    def date(self) -> datetime.date:
        return self._frame.dates[self._index]

    @property
    def tickers(self) -> tuple[str, ...]:
        return self._frame.tickers

    @property
    def account(self) -> Account:
        return self._account

    def price(self, ticker: str) -> float:
        col = self._column(ticker)
        return float(self._frame.prices[self._index, col])

    def prices(self) -> dict[str, float]:
        row = self._frame.prices[self._index]
        return {ticker: float(row[col]) for ticker, col in self._ticker_col.items()}

    def history(self, ticker: str, window: int | None = None) -> NDArray[np.float64]:
        col = self._column(ticker)
        end = self._index + 1
        start = 0 if window is None else max(0, end - window)
        view = self._frame.prices[start:end, col].view()
        view.flags.writeable = False
        return view

    def buy(self, ticker: str, shares: float) -> Trade:
        return self._account.buy(ticker, self.price(ticker), shares, on=self.date)

    def sell(self, ticker: str, shares: float) -> Trade:
        return self._account.sell(ticker, self.price(ticker), shares, on=self.date)

    def rebalance(self, target_weights: Mapping[str, float]) -> list[Trade]:
        return self._account.rebalance(target_weights, self.prices(), on=self.date)

    def _column(self, ticker: str) -> int:
        symbol = ticker.strip().upper()
        if symbol not in self._ticker_col:
            raise DoyajiError(
                "UNKNOWN_TICKER",
                f"Ticker '{symbol}' is not available in the backtest universe.",
                hint=f"Loaded tickers: {', '.join(self._frame.tickers)}",
            )
        return self._ticker_col[symbol]


def _run_single_loop(
    cfg: RunConfig,
    strategy: Strategy,
    frame: PriceFrame,
) -> tuple[NDArray[np.float64], list[Trade], tuple[Cashflow, ...], float]:
    n = len(frame)
    account = Account(
        cfg.initial_capital,
        fractional=cfg.fractional,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
    )
    ctx = _BarContext(frame, account)
    equity = np.empty(n, dtype=np.float64)
    prev_date: datetime.date | None = None
    invested_days = 0

    for idx in range(n):
        ctx.advance(idx)
        current_date = frame.dates[idx]
        _apply_contribution(account, cfg.contribution, prev_date, current_date)
        strategy.on_bar(ctx)
        if len(account) > 0:
            invested_days += 1
        equity[idx] = account.equity(ctx.prices())
        prev_date = current_date

    return equity, list(account.trades), account.cashflows, invested_days / n


def _run_composite_loop(
    cfg: RunConfig,
    composite: Composite,
    frame: PriceFrame,
) -> tuple[NDArray[np.float64], list[Trade], tuple[Cashflow, ...], float]:
    n = len(frame)
    sleeve_accounts = {
        label: Account(
            cfg.initial_capital * composite.weights[label],
            fractional=cfg.fractional,
            fee_bps=cfg.fee_bps,
            slippage_bps=cfg.slippage_bps,
        )
        for label in composite.sleeves
    }
    unallocated_cash = cfg.initial_capital * max(0.0, 1.0 - sum(composite.weights.values()))
    contexts = {label: _BarContext(frame, acc) for label, acc in sleeve_accounts.items()}
    equity = np.empty(n, dtype=np.float64)
    cashflows: list[Cashflow] = []
    prev_date: datetime.date | None = None
    invested_days = 0

    for idx in range(n):
        current_date = frame.dates[idx]
        for ctx in contexts.values():
            ctx.advance(idx)

        if (
            cfg.contribution is not None
            and prev_date is not None
            and period_changed(prev_date, current_date, cfg.contribution.cadence)
            and cfg.contribution.amount != 0
        ):
            _distribute_composite_cashflow(
                sleeve_accounts,
                composite.weights,
                cfg.contribution.amount,
                on=current_date,
            )
            unallocated_cash += cfg.contribution.amount * max(
                0.0, 1.0 - sum(composite.weights.values())
            )
            cashflows.append(Cashflow(date=current_date, amount=cfg.contribution.amount))

        if prev_date is not None and period_changed(prev_date, current_date, composite.rebalance):
            _rebalance_sleeves(sleeve_accounts, contexts, composite.weights, unallocated_cash)

        total_bar = unallocated_cash
        for label, strat in composite.sleeves.items():
            ctx = contexts[label]
            strat.on_bar(ctx)
            total_bar += sleeve_accounts[label].equity(ctx.prices())

        if any(len(acc) > 0 for acc in sleeve_accounts.values()):
            invested_days += 1
        equity[idx] = total_bar
        prev_date = current_date

    all_trades = sorted(
        (trade for acc in sleeve_accounts.values() for trade in acc.trades),
        key=lambda t: t.date,
    )
    return equity, all_trades, tuple(cashflows), invested_days / n


def _apply_contribution(
    account: Account,
    contribution: Contribution | None,
    prev_date: datetime.date | None,
    current_date: datetime.date,
) -> None:
    if contribution is None or prev_date is None:
        return
    if not period_changed(prev_date, current_date, contribution.cadence):
        return
    if contribution.amount > 0:
        account.deposit(contribution.amount, on=current_date)
    elif contribution.amount < 0:
        account.withdraw(min(-contribution.amount, account.cash), on=current_date)


def _distribute_composite_cashflow(
    sleeve_accounts: Mapping[str, Account],
    weights: Mapping[str, float],
    amount: float,
    *,
    on: datetime.date,
) -> None:
    for label, acc in sleeve_accounts.items():
        share = amount * weights[label]
        if share > 0:
            acc.deposit(share, on=on)
        elif share < 0:
            acc.withdraw(min(-share, acc.cash), on=on)


def _rebalance_sleeves(
    sleeve_accounts: Mapping[str, Account],
    contexts: Mapping[str, _BarContext],
    weights: Mapping[str, float],
    unallocated_cash: float,
) -> None:
    sleeve_equities = {
        label: acc.equity(contexts[label].prices()) for label, acc in sleeve_accounts.items()
    }
    total = unallocated_cash + sum(sleeve_equities.values())
    if total <= 0:
        return
    for label, acc in sleeve_accounts.items():
        current_eq = sleeve_equities[label]
        target_eq = total * weights[label]
        if current_eq > 0:
            acc.scale_all(target_eq / current_eq)


def _series_scale(
    frame: PriceFrame,
    *,
    fx_ticker: str | None,
    cpi_ticker: str | None,
) -> NDArray[np.float64]:
    scale = np.ones(len(frame), dtype=np.float64)
    if fx_ticker and fx_ticker in frame.tickers:
        scale = scale * frame.series(fx_ticker)
    if cpi_ticker and cpi_ticker in frame.tickers:
        cpi = frame.series(cpi_ticker)
        scale = scale / (cpi / cpi[0])
    return scale


def _scale_cashflows(
    cashflows: Sequence[Cashflow],
    dates: Sequence[datetime.date],
    scale: NDArray[np.float64],
) -> tuple[Cashflow, ...]:
    if not cashflows:
        return ()
    idx_by_date = {d: i for i, d in enumerate(dates)}
    return tuple(
        Cashflow(date=cf.date, amount=cf.amount * float(scale[idx_by_date[cf.date]]))
        for cf in cashflows
        if cf.date in idx_by_date
    )


def _execution_stats(
    cfg: RunConfig,
    trades: Sequence[Trade],
    equity: NDArray[np.float64],
    dates: Sequence[datetime.date],
) -> ExecutionStats:
    total_days = (dates[-1] - dates[0]).days
    years = total_days / 365.0 if total_days > 0 else 0.0
    mean_equity = float(np.mean(equity)) if len(equity) > 0 else 0.0
    first_day = dates[0]

    rebal_notional = sum(t.shares * t.price for t in trades if t.date > first_day)
    annual_turnover = (
        float((rebal_notional / 2.0) / mean_equity / years)
        if years > 0 and mean_equity > 0
        else 0.0
    )

    rebal: str | None = None
    drift: float | None = None
    target_weights: dict[str, float] = {}
    if isinstance(cfg.strategy, Allocation):
        rebal = cfg.strategy.rebalance.value
        drift = cfg.strategy.drift_band
        target_weights = dict(cfg.strategy.weights)
    elif isinstance(cfg.strategy, Composite):
        rebal = cfg.strategy.rebalance.value
        target_weights = dict(cfg.strategy.weights)

    return ExecutionStats(
        trade_count=len(trades),
        total_fees=float(sum(t.fee for t in trades)),
        annual_turnover=annual_turnover,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
        fractional=cfg.fractional,
        rebalance=rebal,
        drift_band=drift,
        target_weights=target_weights,
    )
