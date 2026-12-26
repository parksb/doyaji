from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from doyaji.account import Account
from doyaji.data import infer_currency
from doyaji.metrics import asset_correlations, compute_drawdown_series, compute_nav, summarize
from doyaji.models import (
    Cashflow,
    Contribution,
    DoyajiError,
    Execution,
    ExecutionStats,
    Frequency,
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
    asset_currencies: dict[str, str] = field(default_factory=dict)
    execution: Execution = Execution.CLOSE
    cash_yield: float | str = 0.0
    warmup_days: int = 0
    frequency: Frequency = Frequency.AUTO


def simulate(
    cfg: RunConfig,
    frame: PriceFrame,
    *,
    start_index: int = 0,
    rolling_years: Sequence[int],
    risk_free_rate: float | str = 0.0,
    benchmark_override: str | None = None,
    fx_ticker: str | None = None,
    cpi_ticker: str | None = None,
) -> Result:
    """Execute a resolved strategy over an aligned PriceFrame and return a full Result."""
    active_benchmark = benchmark_override or cfg.benchmark
    cash_spec = resolve_cash_yield_spec(cfg.cash_yield, risk_free_rate)
    aux_rate_tickers = tuple(
        t
        for t in (
            risk_free_rate if isinstance(risk_free_rate, str) else None,
            cash_spec if isinstance(cash_spec, str) else None,
        )
        if t and t not in cfg.tickers and t != active_benchmark
    )
    excluded_aux = {t for t in (fx_ticker, cpi_ticker, *aux_rate_tickers) if t}

    work_frame = normalize_frame_currency(
        frame,
        cfg.currency,
        asset_currencies=cfg.asset_currencies,
        fx_ticker=fx_ticker,
        excluded_tickers=excluded_aux,
    )
    active_frame = slice_frame(work_frame, start_index)
    n = len(active_frame)
    if n < 2:
        raise DoyajiError(
            "INSUFFICIENT_DATA",
            f"Need at least 2 bars to run a backtest (got {n}).",
        )

    cash_rates = _daily_rate_series(active_frame, cash_spec)

    if isinstance(cfg.strategy, Composite):
        equity, trades, cashflows, time_in_market, warnings = _run_composite_loop(
            cfg, cfg.strategy, work_frame, start_index=start_index, cash_rates=cash_rates
        )
    else:
        equity, trades, cashflows, time_in_market, warnings = _run_single_loop(
            cfg, cfg.strategy, work_frame, start_index=start_index, cash_rates=cash_rates
        )

    if cfg.warmup_days > 0 and start_index < cfg.warmup_days:
        warnings.insert(
            0,
            f"Insufficient warmup history before {active_frame.dates[0].isoformat()}: "
            f"requested {cfg.warmup_days} bars, loaded {start_index}.",
        )
    for warn in active_frame.warnings:
        if warn not in warnings:
            warnings.append(warn)

    bench_prices = (
        active_frame.series(active_benchmark).copy()
        if active_benchmark and active_benchmark in active_frame.tickers
        else None
    )

    scale = _real_scale(active_frame, cpi_ticker=cpi_ticker)
    scaled_equity = equity * scale
    scaled_initial = cfg.initial_capital * float(scale[0])
    scaled_cashflows = _scale_cashflows(cashflows, active_frame.dates, scale)
    scaled_bench = bench_prices * scale if bench_prices is not None else None

    rf_scalar, rf_series = _risk_free_inputs(
        active_frame,
        risk_free_rate,
        cpi_ticker=cpi_ticker,
    )

    nav = compute_nav(active_frame.dates, scaled_equity, scaled_cashflows)
    drawdowns = compute_drawdown_series(nav)
    summary = summarize(
        active_frame.dates,
        scaled_equity,
        scaled_initial,
        scaled_cashflows,
        nav=nav,
        benchmark_prices=scaled_bench,
        risk_free_rate=rf_scalar,
        risk_free_series=rf_series,
        rolling_years=rolling_years,
        time_in_market=time_in_market,
        frequency=cfg.frequency,
    )

    series = [
        SeriesPoint(
            date=active_frame.dates[i],
            equity=float(scaled_equity[i]),
            nav=float(nav[i]),
            drawdown=float(drawdowns[i]),
        )
        for i in range(n)
    ]

    net_contributed = scaled_initial + sum(cf.amount for cf in scaled_cashflows)
    provenance = {k: list(v) for k, v in active_frame.provenance.items()}
    execution = _execution_stats(
        cfg,
        trades,
        equity,
        active_frame.dates,
        risk_free_rate=risk_free_rate,
        cash_spec=cash_spec,
    )
    asset_tickers = asset_only_tickers(
        active_frame.tickers,
        fx_ticker,
        cpi_ticker,
        extra_excluded=aux_rate_tickers,
    )
    corr_matrix = asset_correlations(active_frame, asset_tickers)

    return Result(
        name=cfg.name,
        start=active_frame.dates[0],
        end=active_frame.dates[-1],
        days=(active_frame.dates[-1] - active_frame.dates[0]).days,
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
        warnings=warnings,
        series=series,
        trades=trades,
    )


def slice_frame(frame: PriceFrame, start_index: int) -> PriceFrame:
    """Slice a PriceFrame from start_index onward while clipping provenance intervals."""
    if start_index <= 0:
        return frame
    dates = frame.dates[start_index:]
    prices = frame.prices[start_index:]
    if not dates:
        return PriceFrame(
            dates=(),
            tickers=frame.tickers,
            prices=prices,
            provenance={},
            currency=frame.currency,
            warnings=frame.warnings,
        )
    win_start, win_end = dates[0], dates[-1]
    provenance = {
        ticker: _clip_provenance_strings(segs, win_start, win_end)
        for ticker, segs in frame.provenance.items()
    }
    return PriceFrame(
        dates=dates,
        tickers=frame.tickers,
        prices=prices,
        provenance=provenance,
        currency=frame.currency,
        warnings=frame.warnings,
    )


def asset_only_tickers(
    frame_tickers: Sequence[str],
    fx_ticker: str | None,
    cpi_ticker: str | None,
    *,
    extra_excluded: Sequence[str] = (),
) -> tuple[str, ...]:
    """Filter out auxiliary FX, CPI, and rate tickers from a PriceFrame ticker list."""
    excluded = {t for t in (fx_ticker, cpi_ticker, *extra_excluded) if t}
    return tuple(t for t in frame_tickers if t not in excluded and not t.endswith("=X"))


def resolve_cash_yield_spec(
    cash_yield: float | str,
    risk_free_rate: float | str,
) -> float | str:
    """Resolve the 'rf' alias for cash_yield against the active risk_free_rate."""
    if isinstance(cash_yield, str) and cash_yield.strip().lower() == "rf":
        return risk_free_rate
    return cash_yield


class _BarContext:
    def __init__(
        self,
        frame: PriceFrame,
        account: Account,
        *,
        execution: Execution = Execution.CLOSE,
    ) -> None:
        self._frame = frame
        self._account = account
        self._execution = execution
        self._index = 0
        self._ticker_col = {ticker: i for i, ticker in enumerate(frame.tickers)}
        self._pending: list[tuple[str, str | dict[str, float], float]] = []
        self._cached_prices: dict[str, float] | None = None

    def advance(self, index: int) -> None:
        self._index = index
        self._cached_prices = None

    def flush_pending(self) -> list[Trade]:
        if not self._pending:
            return []
        queued = self._pending
        self._pending = []
        bar_prices = self.prices()
        filled: list[Trade] = []
        for kind, target, shares in queued:
            if kind == "buy" and isinstance(target, str):
                fill_price = self.price(target)
                qty = min(shares, self._account.max_affordable_shares(fill_price))
                if qty > 1e-9:
                    filled.append(self._account.buy(target, fill_price, qty, on=self.date))
            elif kind == "sell" and isinstance(target, str):
                filled.append(self._account.sell(target, self.price(target), shares, on=self.date))
            elif kind == "rebalance" and isinstance(target, dict):
                filled.extend(self._account.rebalance(target, bar_prices, on=self.date))
            elif kind == "invest_cash" and isinstance(target, dict):
                filled.extend(self._account.invest_cash(target, bar_prices, on=self.date))
        return filled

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
        if self._cached_prices is None:
            row = self._frame.prices[self._index]
            self._cached_prices = {
                ticker: float(row[col]) for ticker, col in self._ticker_col.items()
            }
        return self._cached_prices

    def history(self, ticker: str, window: int | None = None) -> NDArray[np.float64]:
        col = self._column(ticker)
        end = self._index + 1
        start = 0 if window is None else max(0, end - window)
        view = self._frame.prices[start:end, col].view()
        view.flags.writeable = False
        return view

    def buy(self, ticker: str, shares: float) -> Trade | None:
        if self._execution is Execution.NEXT_CLOSE:
            self._pending.append(("buy", ticker, shares))
            return None
        return self._account.buy(ticker, self.price(ticker), shares, on=self.date)

    def sell(self, ticker: str, shares: float) -> Trade | None:
        if self._execution is Execution.NEXT_CLOSE:
            self._pending.append(("sell", ticker, shares))
            return None
        return self._account.sell(ticker, self.price(ticker), shares, on=self.date)

    def rebalance(self, target_weights: Mapping[str, float]) -> list[Trade]:
        if self._execution is Execution.NEXT_CLOSE:
            self._pending.append(("rebalance", dict(target_weights), 0.0))
            return []
        return self._account.rebalance(target_weights, self.prices(), on=self.date)

    def invest_cash(self, target_weights: Mapping[str, float]) -> list[Trade]:
        if self._execution is Execution.NEXT_CLOSE:
            self._pending.append(("invest_cash", dict(target_weights), 0.0))
            return []
        return self._account.invest_cash(target_weights, self.prices(), on=self.date)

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
    *,
    start_index: int = 0,
    cash_rates: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], list[Trade], tuple[Cashflow, ...], float, list[str]]:
    n = len(frame) - start_index
    account = Account(
        cfg.initial_capital,
        fractional=cfg.fractional,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
    )
    ctx = _BarContext(frame, account, execution=cfg.execution)
    equity = np.empty(n, dtype=np.float64)
    prev_date: datetime.date | None = None
    invested_days = 0
    warnings: list[str] = []
    target_weights = strategy.weights if isinstance(strategy, Allocation) else None

    for offset, idx in enumerate(range(start_index, len(frame))):
        ctx.advance(idx)
        if offset > 0 and cash_rates is not None:
            account.accrue_interest(float(cash_rates[offset - 1]))
        ctx.flush_pending()
        current_date = frame.dates[idx]
        _apply_contribution(
            account,
            cfg.contribution,
            prev_date,
            current_date,
            ctx.prices(),
            target_weights=target_weights,
            warnings=warnings,
        )
        strategy.on_bar(ctx)
        if len(account) > 0:
            invested_days += 1
        equity[offset] = account.equity(ctx.prices())
        prev_date = current_date

    return equity, list(account.trades), account.cashflows, invested_days / n, warnings


def _run_composite_loop(
    cfg: RunConfig,
    composite: Composite,
    frame: PriceFrame,
    *,
    start_index: int = 0,
    cash_rates: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], list[Trade], tuple[Cashflow, ...], float, list[str]]:
    n = len(frame) - start_index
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
    contexts = {
        label: _BarContext(frame, acc, execution=cfg.execution)
        for label, acc in sleeve_accounts.items()
    }
    equity = np.empty(n, dtype=np.float64)
    cashflows: list[Cashflow] = []
    prev_date: datetime.date | None = None
    invested_days = 0
    warnings: list[str] = []
    unallocated_weight = max(0.0, 1.0 - sum(composite.weights.values()))

    for offset, idx in enumerate(range(start_index, len(frame))):
        current_date = frame.dates[idx]
        if offset > 0 and cash_rates is not None:
            rate = float(cash_rates[offset - 1])
            for acc in sleeve_accounts.values():
                acc.accrue_interest(rate)
            if unallocated_cash > 0:
                unallocated_cash = max(0.0, unallocated_cash * (1.0 + rate))
        for ctx in contexts.values():
            ctx.advance(idx)
            ctx.flush_pending()
        bar_prices = next(iter(contexts.values())).prices()

        if (
            cfg.contribution is not None
            and prev_date is not None
            and period_changed(prev_date, current_date, cfg.contribution.cadence)
            and cfg.contribution.amount != 0
        ):
            actual_cf, unallocated_cash = _distribute_composite_cashflow(
                sleeve_accounts,
                composite.sleeves,
                composite.weights,
                cfg.contribution.amount,
                bar_prices,
                unallocated_cash=unallocated_cash,
                unallocated_weight=unallocated_weight,
                on=current_date,
                warnings=warnings,
            )
            if abs(actual_cf) > 1e-9:
                cashflows.append(Cashflow(date=current_date, amount=actual_cf))

        if prev_date is not None and period_changed(prev_date, current_date, composite.rebalance):
            unallocated_cash = _rebalance_sleeves(
                sleeve_accounts,
                composite.sleeves,
                bar_prices,
                composite.weights,
                unallocated_cash,
                on=current_date,
            )

        total_bar = unallocated_cash
        for label, strat in composite.sleeves.items():
            ctx = contexts[label]
            strat.on_bar(ctx)
            total_bar += sleeve_accounts[label].equity(bar_prices)

        if any(len(acc) > 0 for acc in sleeve_accounts.values()):
            invested_days += 1
        equity[offset] = total_bar
        prev_date = current_date

    all_trades = sorted(
        (trade for acc in sleeve_accounts.values() for trade in acc.trades),
        key=lambda t: t.date,
    )
    return equity, all_trades, tuple(cashflows), invested_days / n, warnings


def _apply_contribution(
    account: Account,
    contribution: Contribution | None,
    prev_date: datetime.date | None,
    current_date: datetime.date,
    prices: Mapping[str, float],
    *,
    target_weights: Mapping[str, float] | None = None,
    warnings: list[str],
) -> None:
    if contribution is None or prev_date is None:
        return
    if not period_changed(prev_date, current_date, contribution.cadence):
        return
    if contribution.amount > 0:
        account.deposit(contribution.amount, on=current_date)
    elif contribution.amount < 0:
        requested = -contribution.amount
        account.raise_cash(requested, prices, on=current_date, target_weights=target_weights)
        actual = min(requested, account.cash)
        if actual > 1e-9:
            account.withdraw(actual, on=current_date)
        if actual + 1e-6 < requested and not any("depleted" in w for w in warnings):
            warnings.append(
                f"Portfolio depleted on {current_date.isoformat()} during withdrawal "
                f"(requested {requested:,.2f}, withdrew {actual:,.2f})."
            )


def _distribute_composite_cashflow(
    sleeve_accounts: Mapping[str, Account],
    sleeves: Mapping[str, Strategy],
    weights: Mapping[str, float],
    amount: float,
    prices: Mapping[str, float],
    *,
    unallocated_cash: float,
    unallocated_weight: float,
    on: datetime.date,
    warnings: list[str],
) -> tuple[float, float]:
    if amount > 0:
        for label, acc in sleeve_accounts.items():
            share = amount * weights[label]
            if share > 0:
                acc.deposit(share, on=on)
        return amount, unallocated_cash + amount * unallocated_weight

    requested_total = -amount
    withdrawn_total = 0.0
    unalloc_req = requested_total * unallocated_weight
    unalloc_take = min(unalloc_req, unallocated_cash)
    unallocated_cash -= unalloc_take
    withdrawn_total += unalloc_take

    for label, acc in sleeve_accounts.items():
        req = requested_total * weights[label]
        if req <= 0:
            continue
        strat = sleeves[label]
        target_w = strat.weights if isinstance(strat, Allocation) else None
        acc.raise_cash(req, prices, on=on, target_weights=target_w)
        actual = min(req, acc.cash)
        if actual > 1e-9:
            acc.withdraw(actual, on=on)
            withdrawn_total += actual

    if withdrawn_total + 1e-6 < requested_total and not any("depleted" in w for w in warnings):
        warnings.append(
            f"Portfolio depleted on {on.isoformat()} during withdrawal "
            f"(requested {requested_total:,.2f}, withdrew {withdrawn_total:,.2f})."
        )
    return -withdrawn_total, unallocated_cash


def _rebalance_sleeves(
    sleeve_accounts: Mapping[str, Account],
    sleeves: Mapping[str, Strategy],
    prices: Mapping[str, float],
    weights: Mapping[str, float],
    unallocated_cash: float,
    *,
    on: datetime.date,
) -> float:
    sleeve_equities = {label: acc.equity(prices) for label, acc in sleeve_accounts.items()}
    total = unallocated_cash + sum(sleeve_equities.values())
    if total <= 0:
        return unallocated_cash

    unallocated_weight = max(0.0, 1.0 - sum(weights.values()))
    target_unallocated = total * unallocated_weight
    transfer_pool = 0.0

    if unallocated_cash > target_unallocated:
        transfer_pool += unallocated_cash - target_unallocated
        unallocated_cash = target_unallocated

    for label, acc in sleeve_accounts.items():
        current_eq = sleeve_equities[label]
        target_eq = total * weights[label]
        excess = current_eq - target_eq
        if excess > 1e-9:
            strat = sleeves[label]
            target_w = strat.weights if isinstance(strat, Allocation) else None
            acc.raise_cash(excess, prices, on=on, target_weights=target_w)
            transfer_pool += acc.transfer_out(excess)

    deficits: list[tuple[str, float]] = []
    for label in sleeve_accounts:
        deficit = total * weights[label] - sleeve_equities[label]
        if deficit > 1e-9:
            deficits.append((label, deficit))

    unalloc_deficit = max(0.0, target_unallocated - unallocated_cash)
    total_deficits = unalloc_deficit + sum(d for _, d in deficits)
    if total_deficits <= 1e-9 or transfer_pool <= 1e-9:
        return unallocated_cash + transfer_pool

    scale = min(1.0, transfer_pool / total_deficits)
    if unalloc_deficit > 0:
        alloc_add = unalloc_deficit * scale
        unallocated_cash += alloc_add
        transfer_pool -= alloc_add

    for label, deficit in deficits:
        share = min(deficit * scale, transfer_pool)
        if share <= 1e-9:
            continue
        acc = sleeve_accounts[label]
        strat = sleeves[label]
        deploy_weights = _sleeve_deploy_weights(acc, strat, prices)
        acc.transfer_in(share)
        transfer_pool -= share
        if deploy_weights:
            acc.invest_cash(deploy_weights, prices, on=on)

    return unallocated_cash + max(0.0, transfer_pool)


def _sleeve_deploy_weights(
    account: Account,
    strategy: Strategy,
    prices: Mapping[str, float],
) -> dict[str, float]:
    if isinstance(strategy, Allocation):
        return dict(strategy.weights)
    if len(account) == 0:
        return {}
    current = account.weights(prices)
    total_w = sum(current.values())
    if total_w <= 1e-9:
        return {}
    return {ticker: weight / total_w for ticker, weight in current.items()}


def normalize_frame_currency(
    frame: PriceFrame,
    target_currency: str,
    *,
    asset_currencies: Mapping[str, str],
    fx_ticker: str | None,
    excluded_tickers: set[str],
) -> PriceFrame:
    """Convert non-auxiliary price columns in a raw PriceFrame into target_currency."""
    if frame.currency == target_currency:
        return frame

    prices = frame.prices.copy()
    changed = False

    def fx_series(ccy: str) -> NDArray[np.float64] | None:
        candidates: list[str] = []
        if fx_ticker and (ccy == target_currency or target_currency == "USD"):
            candidates.append(fx_ticker)
        candidates.append(f"{ccy}=X")
        for sym in candidates:
            if sym in frame.tickers:
                return frame.series(sym)
        return None

    for col, ticker in enumerate(frame.tickers):
        if ticker in excluded_tickers or ticker.endswith("=X") or ticker.startswith("FRED:"):
            continue
        src_ccy = frame.currency or infer_currency(ticker, asset_currencies)
        if src_ccy == target_currency:
            continue
        factor = np.ones(len(frame), dtype=np.float64)
        if src_ccy != "USD":
            src_fx = fx_series(src_ccy)
            if src_fx is None:
                continue
            factor = factor / src_fx
        if target_currency != "USD":
            dst_fx = fx_series(target_currency)
            if dst_fx is None:
                continue
            factor = factor * dst_fx
        prices[:, col] = prices[:, col] * factor
        changed = True

    if not changed:
        return frame
    return PriceFrame(
        dates=frame.dates,
        tickers=frame.tickers,
        prices=prices,
        provenance=frame.provenance,
        currency=target_currency,
        warnings=frame.warnings,
    )


def _real_scale(
    frame: PriceFrame,
    *,
    cpi_ticker: str | None,
) -> NDArray[np.float64]:
    scale = np.ones(len(frame), dtype=np.float64)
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
    *,
    risk_free_rate: float | str = 0.0,
    cash_spec: float | str = 0.0,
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
        execution=cfg.execution.value,
        warmup_days=cfg.warmup_days,
        risk_free_rate=_format_rate_spec(risk_free_rate),
        cash_yield=_format_rate_spec(cash_spec),
        target_weights=target_weights,
    )


def _risk_free_inputs(
    frame: PriceFrame,
    risk_free_rate: float | str,
    *,
    cpi_ticker: str | None,
) -> tuple[float, NDArray[np.float64] | None]:
    if isinstance(risk_free_rate, str):
        rf_series = _daily_rate_series(frame, risk_free_rate)
        rf_scalar = 0.0
    else:
        rf_scalar = float(risk_free_rate)
        rf_series = None

    if cpi_ticker and cpi_ticker in frame.tickers:
        if rf_series is None and rf_scalar != 0.0:
            rf_series = _daily_rate_series(frame, rf_scalar)
        if rf_series is not None:
            cpi = frame.series(cpi_ticker)
            prev_cpi = cpi[:-1]
            infl_ratio = np.where(prev_cpi > 0.0, cpi[1:] / prev_cpi, 1.0)
            rf_series = (1.0 + rf_series) / infl_ratio - 1.0
            rf_scalar = 0.0

    return rf_scalar, rf_series


def _daily_rate_series(
    frame: PriceFrame,
    spec: float | str,
) -> NDArray[np.float64] | None:
    n = len(frame)
    if n < 2:
        return None
    if isinstance(spec, (int, float)):
        rate = float(spec)
        if rate == 0.0:
            return None
        dt = np.array(
            [max(1, (frame.dates[i] - frame.dates[i - 1]).days) for i in range(1, n)],
            dtype=np.float64,
        )
        return rate * (dt / 365.0)

    ticker = spec.strip().upper()
    if ticker not in frame.tickers:
        raise DoyajiError(
            "UNKNOWN_TICKER",
            f"Rate ticker '{ticker}' is not loaded in price frame.",
            hint=f"Available tickers: {', '.join(frame.tickers)}",
        )
    series = frame.series(ticker)
    if ticker.startswith("FRED:") or ticker.startswith("^"):
        dt = np.array(
            [max(1, (frame.dates[i] - frame.dates[i - 1]).days) for i in range(1, n)],
            dtype=np.float64,
        )
        return (series[:-1] / 100.0) * (dt / 365.0)

    prev = series[:-1]
    return np.where(prev > 0.0, series[1:] / prev - 1.0, 0.0)


def _format_rate_spec(spec: float | str) -> str | None:
    if isinstance(spec, str):
        cleaned = spec.strip().upper()
        return cleaned or None
    val = float(spec)
    return None if val == 0.0 else f"{val * 100:.2f}%"


def _clip_provenance_strings(
    segments: Sequence[str],
    win_start: datetime.date,
    win_end: datetime.date,
) -> tuple[str, ...]:
    clipped: list[str] = []
    for raw in segments:
        if ".." not in raw or ":" not in raw:
            clipped.append(raw)
            continue
        source, span = raw.rsplit(":", 1)
        lo_raw, hi_raw = span.split("..", 1)
        try:
            lo = max(datetime.date.fromisoformat(lo_raw), win_start)
            hi = min(datetime.date.fromisoformat(hi_raw), win_end)
        except ValueError:
            clipped.append(raw)
            continue
        if lo <= hi:
            clipped.append(f"{source}:{lo.isoformat()}..{hi.isoformat()}")
    return tuple(clipped)
