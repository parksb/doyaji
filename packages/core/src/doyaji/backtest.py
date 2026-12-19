from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from doyaji.account import Account
from doyaji.data import Provider, load
from doyaji.metrics import asset_correlations, compute_drawdown_series, compute_nav, summarize
from doyaji.models import (
    Cashflow,
    Comparison,
    Contribution,
    DoyajiError,
    ExecutionStats,
    PortfolioSpec,
    PriceFrame,
    Rebalance,
    Result,
    SeriesPoint,
    Trade,
)
from doyaji.strategy import Allocation, Composite, Strategy, WeightFn, adapt, period_changed

type ScenarioInput = Strategy | WeightFn | PortfolioSpec


def run(
    strategy: ScenarioInput,
    *,
    prices: PriceFrame | None = None,
    tickers: Sequence[str] = (),
    proxies: Mapping[str, Sequence[str]] | None = None,
    start: datetime.date | None = None,
    end: datetime.date | None = None,
    initial_capital: float | None = None,
    fractional: bool | None = None,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
    contribution: Contribution | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    rolling_years: Sequence[int] = (),
    risk_free_rate: float = 0.0,
    name: str | None = None,
    provider: Provider | None = None,
    csv_dir: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    cache_path: Path | None = None,
) -> Result:
    """Run a single backtest over aligned daily prices and return a typed Result."""
    cfg = _resolve_config(
        strategy,
        tickers=tickers,
        proxies=proxies,
        start=start,
        end=end,
        initial_capital=initial_capital,
        fractional=fractional,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        contribution=contribution,
        benchmark=benchmark,
        currency=currency,
        name=name,
    )

    active_fx = _resolve_fx_ticker(cfg.currency, fx_ticker)
    active_cpi = cpi_ticker.strip().upper() if real else None

    frame = prices or _load_scenario_prices(
        cfg.tickers,
        cfg.benchmark,
        cfg.start,
        cfg.end,
        proxies=cfg.proxies,
        extra_tickers=_optional_tickers(active_fx, active_cpi),
        provider=provider,
        csv_dir=csv_dir,
        offline=offline,
        refresh=refresh,
        cache_path=cache_path,
    )

    return _simulate(
        cfg,
        frame,
        rolling_years=rolling_years,
        risk_free_rate=risk_free_rate,
        fx_ticker=active_fx,
        cpi_ticker=active_cpi,
    )


def compare(
    scenarios: Sequence[ScenarioInput] | Mapping[str, ScenarioInput],
    *,
    prices: PriceFrame | None = None,
    tickers: Sequence[str] = (),
    proxies: Mapping[str, Sequence[str]] | None = None,
    start: datetime.date | None = None,
    end: datetime.date | None = None,
    initial_capital: float | None = None,
    fractional: bool | None = None,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
    contribution: Contribution | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    rolling_years: Sequence[int] = (),
    risk_free_rate: float = 0.0,
    provider: Provider | None = None,
    csv_dir: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    cache_path: Path | None = None,
) -> Comparison:
    """Compare multiple strategies on a single shared price matrix."""
    named_items = _normalize_scenarios(scenarios)
    if not named_items:
        raise DoyajiError("EMPTY_SCENARIOS", "At least one strategy is required for comparison.")

    configs = [
        _resolve_config(
            item,
            tickers=tickers,
            proxies=proxies,
            start=start,
            end=end,
            initial_capital=initial_capital,
            fractional=fractional,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            contribution=contribution,
            benchmark=benchmark,
            currency=currency,
            name=label,
        )
        for label, item in named_items
    ]

    all_tickers = _collect_tickers(configs)
    all_proxies = _collect_proxies(configs)
    resolved_start = start or min(c.start for c in configs)
    resolved_end = end or max(c.end for c in configs)
    resolved_benchmark = benchmark or next((c.benchmark for c in configs if c.benchmark), None)
    resolved_currency = configs[0].currency
    active_fx = _resolve_fx_ticker(resolved_currency, fx_ticker)
    active_cpi = cpi_ticker.strip().upper() if real else None

    frame = prices or _load_scenario_prices(
        all_tickers,
        resolved_benchmark,
        resolved_start,
        resolved_end,
        proxies=all_proxies,
        extra_tickers=_optional_tickers(active_fx, active_cpi),
        provider=provider,
        csv_dir=csv_dir,
        offline=offline,
        refresh=refresh,
        cache_path=cache_path,
    )

    results = [
        _simulate(
            cfg,
            frame,
            rolling_years=rolling_years,
            risk_free_rate=risk_free_rate,
            benchmark_override=resolved_benchmark,
            fx_ticker=active_fx,
            cpi_ticker=active_cpi,
        )
        for cfg in configs
    ]

    asset_tickers = _asset_only_tickers(frame.tickers, active_fx, active_cpi)
    corr_matrix = asset_correlations(frame, asset_tickers)

    return Comparison(
        start=frame.dates[0],
        end=frame.dates[-1],
        days=(frame.dates[-1] - frame.dates[0]).days,
        currency=resolved_currency,
        real=real,
        benchmark=resolved_benchmark,
        correlations=corr_matrix,
        results=results,
    )


type SortMetric = Literal["sharpe", "cagr", "twrr", "calmar", "mdd", "volatility"]


def sweep(
    tickers: Sequence[str],
    *,
    step: int = 10,
    rebalances: Sequence[Rebalance | str] = (Rebalance.QUARTERLY,),
    sort_by: SortMetric = "sharpe",
    top: int | None = 10,
    max_combos: int = 500,
    prices: PriceFrame | None = None,
    proxies: Mapping[str, Sequence[str]] | None = None,
    start: datetime.date | None = None,
    end: datetime.date | None = None,
    initial_capital: float | None = None,
    fractional: bool | None = None,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
    contribution: Contribution | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    rolling_years: Sequence[int] = (),
    risk_free_rate: float = 0.0,
    provider: Provider | None = None,
    csv_dir: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    cache_path: Path | None = None,
) -> Comparison:
    """Sweep simplex weight allocations and rebalancing schedules on one shared price matrix."""
    cleaned = _merge_tickers(tickers, ())
    if len(cleaned) < 2:
        raise DoyajiError(
            "INVALID_SWEEP",
            "sweep requires at least two tickers.",
            hint="Pass comma-separated tickers, e.g. VOO,VGIT or VOO,VGIT,GLD.",
        )
    if step <= 0 or step > 100 or 100 % step != 0:
        raise DoyajiError(
            "INVALID_STEP",
            f"step must be a positive divisor of 100 (got {step}).",
            hint="Use values such as 5, 10, 20, or 25.",
        )

    rebal_list = tuple(Rebalance(r) for r in rebalances)
    if not rebal_list:
        raise DoyajiError("INVALID_SWEEP", "At least one rebalance schedule is required.")

    units = 100 // step
    total_combos = math.comb(units + len(cleaned) - 1, len(cleaned) - 1) * len(rebal_list)
    if total_combos > max_combos:
        raise DoyajiError(
            "SWEEP_TOO_LARGE",
            f"Sweep would generate {total_combos} combinations (limit {max_combos}).",
            hint="Increase --step, reduce tickers, or raise --max-combos.",
        )

    scenarios: dict[str, ScenarioInput] = {}
    multi_rebal = len(rebal_list) > 1
    for counts in _simplex_tuples(len(cleaned), units):
        weights = {
            cleaned[i]: (counts[i] * step) / 100.0 for i in range(len(cleaned)) if counts[i] > 0
        }
        base_label = ",".join(f"{t}:{round(w * 100):g}" for t, w in weights.items())
        for rebal in rebal_list:
            label = f"{base_label}@{rebal.value}" if multi_rebal else base_label
            scenarios[label] = Allocation(weights, rebalance=rebal, name=label)

    comparison = compare(
        scenarios,
        prices=prices,
        tickers=cleaned,
        proxies=proxies,
        start=start,
        end=end,
        initial_capital=initial_capital,
        fractional=fractional,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        contribution=contribution,
        benchmark=benchmark,
        currency=currency,
        real=real,
        fx_ticker=fx_ticker,
        cpi_ticker=cpi_ticker,
        rolling_years=rolling_years,
        risk_free_rate=risk_free_rate,
        provider=provider,
        csv_dir=csv_dir,
        offline=offline,
        refresh=refresh,
        cache_path=cache_path,
    )

    ranked = sorted(comparison.results, key=lambda r: _sort_key(r, sort_by))
    if top is not None and top > 0:
        ranked = ranked[:top]

    return Comparison(
        start=comparison.start,
        end=comparison.end,
        days=comparison.days,
        currency=comparison.currency,
        real=comparison.real,
        benchmark=comparison.benchmark,
        correlations=comparison.correlations,
        results=ranked,
    )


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


class _RunConfig:
    def __init__(
        self,
        *,
        name: str,
        strategy: Strategy,
        tickers: tuple[str, ...],
        proxies: dict[str, tuple[str, ...]],
        start: datetime.date,
        end: datetime.date,
        initial_capital: float,
        fractional: bool,
        fee_bps: float,
        slippage_bps: float,
        contribution: Contribution | None,
        benchmark: str | None,
        currency: str,
    ) -> None:
        self.name = name
        self.strategy = strategy
        self.tickers = tickers
        self.proxies = proxies
        self.start = start
        self.end = end
        self.initial_capital = initial_capital
        self.fractional = fractional
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps
        self.contribution = contribution
        self.benchmark = benchmark
        self.currency = currency


def _resolve_config(
    raw: ScenarioInput,
    *,
    tickers: Sequence[str],
    proxies: Mapping[str, Sequence[str]] | None,
    start: datetime.date | None,
    end: datetime.date | None,
    initial_capital: float | None,
    fractional: bool | None,
    fee_bps: float | None,
    slippage_bps: float | None,
    contribution: Contribution | None,
    benchmark: str | None,
    currency: str | None,
    name: str | None,
) -> _RunConfig:
    today = datetime.date.today()
    default_start = datetime.date(today.year - 5, today.month, min(today.day, 28))

    if isinstance(raw, PortfolioSpec):
        spec = raw.validated()
        strategy: Strategy = Allocation(
            spec.weights,
            rebalance=spec.rebalance,
            drift_band=spec.drift_band,
            name=name or spec.name,
        )
        resolved_tickers = _merge_tickers(list(spec.weights.keys()), tickers)
        merged_proxies = _merge_proxies(spec.proxies, proxies)
        return _RunConfig(
            name=name or spec.name,
            strategy=strategy,
            tickers=resolved_tickers,
            proxies=merged_proxies,
            start=start or spec.start or default_start,
            end=end or spec.end or today,
            initial_capital=initial_capital
            if initial_capital is not None
            else spec.initial_capital,
            fractional=fractional if fractional is not None else spec.fractional,
            fee_bps=fee_bps if fee_bps is not None else spec.fee_bps,
            slippage_bps=slippage_bps if slippage_bps is not None else spec.slippage_bps,
            contribution=contribution if contribution is not None else spec.contribution,
            benchmark=_norm_opt(benchmark) or spec.benchmark,
            currency=(currency or spec.currency).upper(),
        )

    adapted = adapt(raw, name=name, tickers=tickers)
    declared = getattr(adapted, "tickers", ())
    resolved_tickers = _merge_tickers(declared, tickers)
    resolved_name = name or getattr(adapted, "name", type(adapted).__name__)

    return _RunConfig(
        name=str(resolved_name),
        strategy=adapted,
        tickers=resolved_tickers,
        proxies=_merge_proxies(None, proxies),
        start=start or default_start,
        end=end or today,
        initial_capital=initial_capital if initial_capital is not None else 100_000.0,
        fractional=fractional if fractional is not None else True,
        fee_bps=fee_bps if fee_bps is not None else 0.0,
        slippage_bps=slippage_bps if slippage_bps is not None else 0.0,
        contribution=contribution,
        benchmark=_norm_opt(benchmark),
        currency=(currency or "USD").upper(),
    )


def _simulate(
    cfg: _RunConfig,
    frame: PriceFrame,
    *,
    rolling_years: Sequence[int],
    risk_free_rate: float,
    benchmark_override: str | None = None,
    fx_ticker: str | None = None,
    cpi_ticker: str | None = None,
) -> Result:
    n = len(frame)
    if n < 2:
        raise DoyajiError(
            "INSUFFICIENT_DATA",
            f"Need at least 2 trading days to run a backtest (got {n}).",
        )

    if isinstance(cfg.strategy, Composite):
        equity, trades, cashflows = _run_composite_loop(cfg, cfg.strategy, frame)
    else:
        equity, trades, cashflows = _run_single_loop(cfg, cfg.strategy, frame)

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
    asset_tickers = _asset_only_tickers(frame.tickers, fx_ticker, cpi_ticker)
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


def _run_single_loop(
    cfg: _RunConfig,
    strategy: Strategy,
    frame: PriceFrame,
) -> tuple[NDArray[np.float64], list[Trade], tuple[Cashflow, ...]]:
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

    for idx in range(n):
        ctx.advance(idx)
        current_date = frame.dates[idx]
        _apply_contribution(account, cfg.contribution, prev_date, current_date)
        strategy.on_bar(ctx)
        equity[idx] = account.equity(ctx.prices())
        prev_date = current_date

    return equity, list(account.trades), account.cashflows


def _run_composite_loop(
    cfg: _RunConfig,
    composite: Composite,
    frame: PriceFrame,
) -> tuple[NDArray[np.float64], list[Trade], tuple[Cashflow, ...]]:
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

        equity[idx] = total_bar
        prev_date = current_date

    all_trades = sorted(
        (trade for acc in sleeve_accounts.values() for trade in acc.trades),
        key=lambda t: t.date,
    )
    return equity, all_trades, tuple(cashflows)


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


def _load_scenario_prices(
    tickers: Sequence[str],
    benchmark: str | None,
    start: datetime.date,
    end: datetime.date,
    *,
    proxies: Mapping[str, Sequence[str]] | None,
    extra_tickers: Sequence[str],
    provider: Provider | None,
    csv_dir: Path | None,
    offline: bool,
    refresh: bool,
    cache_path: Path | None,
) -> PriceFrame:
    needed = [*tickers, *extra_tickers]
    if benchmark:
        needed.append(benchmark)
    return load(
        needed,
        start,
        end,
        proxies=proxies,
        provider=provider,
        csv_dir=csv_dir,
        offline=offline,
        refresh=refresh,
        cache_path=cache_path,
    )


def _resolve_fx_ticker(currency: str, fx_ticker: str | None) -> str | None:
    if fx_ticker:
        return fx_ticker.strip().upper()
    code = currency.strip().upper()
    return None if code == "USD" else f"{code}=X"


def _optional_tickers(*values: str | None) -> tuple[str, ...]:
    return tuple(v for v in values if v)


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


def _normalize_scenarios(
    scenarios: Sequence[ScenarioInput] | Mapping[str, ScenarioInput],
) -> list[tuple[str | None, ScenarioInput]]:
    if isinstance(scenarios, Mapping):
        return list(scenarios.items())
    return [(None, item) for item in scenarios]


def _collect_tickers(configs: Sequence[_RunConfig]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for cfg in configs:
        for ticker in cfg.tickers:
            if ticker not in seen:
                seen.add(ticker)
                ordered.append(ticker)
    return tuple(ordered)


def _collect_proxies(configs: Sequence[_RunConfig]) -> dict[str, tuple[str, ...]]:
    merged: dict[str, tuple[str, ...]] = {}
    for cfg in configs:
        for ticker, chain in cfg.proxies.items():
            if ticker not in merged:
                merged[ticker] = chain
    return merged


def _merge_proxies(
    base: Mapping[str, Sequence[str]] | None,
    override: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    merged: dict[str, tuple[str, ...]] = {}
    for source in (base, override):
        if not source:
            continue
        for raw_key, raw_chain in source.items():
            key = raw_key.strip().upper()
            chain = tuple(t.strip().upper() for t in raw_chain if t.strip())
            if key and chain:
                merged[key] = chain
    return merged


def _merge_tickers(first: Sequence[str], second: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in (*first, *second):
        ticker = raw.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            ordered.append(ticker)
    return tuple(ordered)


def _norm_opt(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().upper()
    return cleaned or None


def _simplex_tuples(n: int, total: int) -> list[tuple[int, ...]]:
    if n == 1:
        return [(total,)]
    combos: list[tuple[int, ...]] = []
    for head in range(total, -1, -1):
        for tail in _simplex_tuples(n - 1, total - head):
            combos.append((head, *tail))
    return combos


def _sort_key(result: Result, metric: SortMetric) -> tuple[int, float]:
    s = result.summary
    if metric == "volatility":
        return (0, s.volatility)
    if metric == "mdd":
        return (0, -s.mdd.depth)
    if metric == "calmar":
        return (1, 0.0) if s.calmar is None else (0, -s.calmar)
    value = getattr(s, metric)
    return (0, -float(value))


def _execution_stats(
    cfg: _RunConfig,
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


def _asset_only_tickers(
    frame_tickers: Sequence[str],
    fx_ticker: str | None,
    cpi_ticker: str | None,
) -> tuple[str, ...]:
    excluded = {t for t in (fx_ticker, cpi_ticker) if t}
    return tuple(t for t in frame_tickers if t not in excluded)
