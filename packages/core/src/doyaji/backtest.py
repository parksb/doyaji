from __future__ import annotations

import datetime
import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from doyaji.data import Provider, infer_default_currency, load
from doyaji.engine import (
    RunConfig,
    asset_only_tickers,
    normalize_frame_currency,
    resolve_cash_yield_spec,
    simulate,
    slice_frame,
)
from doyaji.metrics import asset_correlations
from doyaji.models import (
    Calendar,
    Comparison,
    Contribution,
    DoyajiError,
    Execution,
    Frequency,
    PortfolioSpec,
    PriceFrame,
    Rebalance,
    Result,
)
from doyaji.strategy import Allocation, Strategy, WeightFn, adapt

type ScenarioInput = Strategy | WeightFn | PortfolioSpec
type SortMetric = Literal["sharpe", "cagr", "twrr", "calmar", "mdd", "volatility"]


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
    execution: Execution | str | None = None,
    cash_yield: float | str | None = None,
    contribution: Contribution | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    asset_currencies: Mapping[str, str] | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    rolling_years: Sequence[int] = (),
    risk_free_rate: float | str = 0.0,
    warmup_days: int | None = None,
    frequency: Frequency | str = Frequency.AUTO,
    calendar: Calendar | str = Calendar.UNION,
    name: str | None = None,
    provider: Provider | None = None,
    csv_dir: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    cache_path: Path | None = None,
) -> Result:
    """Run a single backtest over aligned prices and return a typed Result."""
    resolved_rf = _normalize_rate_spec(risk_free_rate, allow_rf_alias=False)
    resolved_freq = _resolve_frequency(frequency)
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
        execution=execution,
        cash_yield=cash_yield,
        contribution=contribution,
        benchmark=benchmark,
        currency=currency,
        asset_currencies=asset_currencies,
        warmup_days=warmup_days,
        frequency=resolved_freq,
        name=name,
    )

    active_fx = fx_ticker.strip().upper() if fx_ticker else None
    active_cpi = cpi_ticker.strip().upper() if real else None
    resolved_cash = resolve_cash_yield_spec(cfg.cash_yield, resolved_rf)
    rate_tickers = _rate_tickers(resolved_rf, resolved_cash)

    frame = prices or _load_scenario_prices(
        cfg.tickers,
        cfg.benchmark,
        cfg.start,
        cfg.end,
        warmup_days=cfg.warmup_days,
        proxies=cfg.proxies,
        aux_tickers=_optional_tickers(active_cpi, *rate_tickers),
        currency=cfg.currency,
        asset_currencies=cfg.asset_currencies,
        fx_ticker=active_fx,
        calendar=calendar,
        provider=provider,
        csv_dir=csv_dir,
        offline=offline,
        refresh=refresh,
        cache_path=cache_path,
    )
    start_index = _resolve_start_index(
        frame,
        cfg.start,
        apply_start=(prices is None or start is not None),
    )

    return simulate(
        cfg,
        frame,
        start_index=start_index,
        rolling_years=rolling_years,
        risk_free_rate=resolved_rf,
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
    execution: Execution | str | None = None,
    cash_yield: float | str | None = None,
    contribution: Contribution | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    asset_currencies: Mapping[str, str] | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    rolling_years: Sequence[int] = (),
    risk_free_rate: float | str = 0.0,
    warmup_days: int | None = None,
    frequency: Frequency | str = Frequency.AUTO,
    calendar: Calendar | str = Calendar.UNION,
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

    resolved_rf = _normalize_rate_spec(risk_free_rate, allow_rf_alias=False)
    resolved_freq = _resolve_frequency(frequency)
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
            execution=execution,
            cash_yield=cash_yield,
            contribution=contribution,
            benchmark=benchmark,
            currency=currency,
            asset_currencies=asset_currencies,
            warmup_days=warmup_days,
            frequency=resolved_freq,
            name=label,
        )
        for label, item in named_items
    ]

    all_tickers = _collect_tickers(configs)
    all_proxies = _collect_proxies(configs)
    all_asset_ccys = _collect_asset_currencies(configs)
    resolved_start = start or min(c.start for c in configs)
    resolved_end = end or max(c.end for c in configs)
    max_warmup = max(c.warmup_days for c in configs)
    resolved_benchmark = benchmark or next((c.benchmark for c in configs if c.benchmark), None)
    resolved_currency = _resolve_comparison_currency(
        currency,
        named_items,
        all_tickers,
        all_asset_ccys,
    )
    configs = [
        RunConfig(
            name=c.name,
            strategy=c.strategy,
            tickers=c.tickers,
            proxies=c.proxies,
            start=c.start,
            end=c.end,
            initial_capital=c.initial_capital,
            fractional=c.fractional,
            fee_bps=c.fee_bps,
            slippage_bps=c.slippage_bps,
            contribution=c.contribution,
            benchmark=c.benchmark,
            currency=resolved_currency,
            asset_currencies=all_asset_ccys,
            execution=c.execution,
            cash_yield=c.cash_yield,
            warmup_days=c.warmup_days,
            frequency=c.frequency,
        )
        for c in configs
    ]

    active_fx = fx_ticker.strip().upper() if fx_ticker else None
    active_cpi = cpi_ticker.strip().upper() if real else None
    rate_tickers = _rate_tickers(
        resolved_rf,
        *(resolve_cash_yield_spec(c.cash_yield, resolved_rf) for c in configs),
    )

    frame = prices or _load_scenario_prices(
        all_tickers,
        resolved_benchmark,
        resolved_start,
        resolved_end,
        warmup_days=max_warmup,
        proxies=all_proxies,
        aux_tickers=_optional_tickers(active_cpi, *rate_tickers),
        currency=resolved_currency,
        asset_currencies=all_asset_ccys,
        fx_ticker=active_fx,
        calendar=calendar,
        provider=provider,
        csv_dir=csv_dir,
        offline=offline,
        refresh=refresh,
        cache_path=cache_path,
    )
    start_index = _resolve_start_index(
        frame,
        resolved_start,
        apply_start=(prices is None or start is not None),
    )

    results = [
        simulate(
            cfg,
            frame,
            start_index=start_index,
            rolling_years=rolling_years,
            risk_free_rate=resolved_rf,
            benchmark_override=resolved_benchmark,
            fx_ticker=active_fx,
            cpi_ticker=active_cpi,
        )
        for cfg in configs
    ]

    aux_rate_tickers = tuple(
        t for t in rate_tickers if t not in all_tickers and t != resolved_benchmark
    )
    excluded_aux = {t for t in (active_fx, active_cpi, *aux_rate_tickers) if t}
    norm_frame = normalize_frame_currency(
        frame,
        resolved_currency,
        asset_currencies=all_asset_ccys,
        fx_ticker=active_fx,
        excluded_tickers=excluded_aux,
    )
    active_frame = slice_frame(norm_frame, start_index)
    asset_tickers = asset_only_tickers(
        active_frame.tickers,
        active_fx,
        active_cpi,
        extra_excluded=aux_rate_tickers,
    )
    corr_matrix = asset_correlations(active_frame, asset_tickers)

    return Comparison(
        start=active_frame.dates[0],
        end=active_frame.dates[-1],
        days=(active_frame.dates[-1] - active_frame.dates[0]).days,
        currency=resolved_currency,
        real=real,
        benchmark=resolved_benchmark,
        correlations=corr_matrix,
        results=results,
    )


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
    execution: Execution | str | None = None,
    cash_yield: float | str | None = None,
    contribution: Contribution | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    asset_currencies: Mapping[str, str] | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    rolling_years: Sequence[int] = (),
    risk_free_rate: float | str = 0.0,
    frequency: Frequency | str = Frequency.AUTO,
    calendar: Calendar | str = Calendar.UNION,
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
        execution=execution,
        cash_yield=cash_yield,
        contribution=contribution,
        benchmark=benchmark,
        currency=currency,
        asset_currencies=asset_currencies,
        real=real,
        fx_ticker=fx_ticker,
        cpi_ticker=cpi_ticker,
        rolling_years=rolling_years,
        risk_free_rate=risk_free_rate,
        frequency=frequency,
        calendar=calendar,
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
    execution: Execution | str | None,
    cash_yield: float | str | None,
    contribution: Contribution | None,
    benchmark: str | None,
    currency: str | None,
    asset_currencies: Mapping[str, str] | None,
    warmup_days: int | None,
    frequency: Frequency,
    name: str | None,
) -> RunConfig:
    if warmup_days is not None and warmup_days < 0:
        raise DoyajiError(
            "INVALID_WARMUP",
            f"warmup_days must be non-negative (got {warmup_days}).",
        )

    today = datetime.date.today()
    default_start = datetime.date(today.year - 5, today.month, min(today.day, 28))

    resolved_exec = _resolve_execution(execution)
    resolved_cash_override = (
        _normalize_rate_spec(cash_yield, allow_rf_alias=True) if cash_yield is not None else None
    )

    if isinstance(raw, PortfolioSpec):
        spec = raw.validated()
        strategy: Strategy = Allocation(
            spec.weights,
            rebalance=spec.rebalance,
            drift_band=spec.drift_band,
            name=name or spec.name,
        )
        spec_cash = _normalize_rate_spec(spec.cash_yield, allow_rf_alias=True)
        merged_tickers = _merge_tickers(list(spec.weights.keys()), tickers)
        merged_ccys = _merge_asset_currencies(spec.asset_currencies, asset_currencies)
        resolved_ccy = (
            currency.strip().upper()
            if currency
            else (spec.currency or infer_default_currency(merged_tickers, merged_ccys))
        )
        return RunConfig(
            name=name or spec.name,
            strategy=strategy,
            tickers=merged_tickers,
            proxies=_merge_proxies(spec.proxies, proxies),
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
            currency=resolved_ccy,
            asset_currencies=merged_ccys,
            execution=resolved_exec if resolved_exec is not None else spec.execution,
            cash_yield=resolved_cash_override if resolved_cash_override is not None else spec_cash,
            warmup_days=warmup_days if warmup_days is not None else 0,
            frequency=frequency,
        )

    adapted = adapt(raw, name=name, tickers=tickers, warmup_days=warmup_days)
    declared = getattr(adapted, "tickers", ())
    resolved_name = name or getattr(adapted, "name", type(adapted).__name__)
    resolved_warmup = (
        warmup_days
        if warmup_days is not None
        else max(0, int(getattr(adapted, "warmup_days", 0) or 0))
    )
    merged_tickers = _merge_tickers(declared, tickers)
    merged_ccys = _merge_asset_currencies(None, asset_currencies)
    resolved_ccy = (
        currency.strip().upper()
        if currency
        else infer_default_currency(merged_tickers, merged_ccys)
    )

    return RunConfig(
        name=str(resolved_name),
        strategy=adapted,
        tickers=merged_tickers,
        proxies=_merge_proxies(None, proxies),
        start=start or default_start,
        end=end or today,
        initial_capital=initial_capital if initial_capital is not None else 100_000.0,
        fractional=fractional if fractional is not None else True,
        fee_bps=fee_bps if fee_bps is not None else 0.0,
        slippage_bps=slippage_bps if slippage_bps is not None else 0.0,
        contribution=contribution,
        benchmark=_norm_opt(benchmark),
        currency=resolved_ccy,
        asset_currencies=merged_ccys,
        execution=resolved_exec if resolved_exec is not None else Execution.CLOSE,
        cash_yield=resolved_cash_override if resolved_cash_override is not None else 0.0,
        warmup_days=resolved_warmup,
        frequency=frequency,
    )


def _load_scenario_prices(
    tickers: Sequence[str],
    benchmark: str | None,
    start: datetime.date,
    end: datetime.date,
    *,
    warmup_days: int = 0,
    proxies: Mapping[str, Sequence[str]] | None,
    aux_tickers: Sequence[str],
    currency: str,
    asset_currencies: Mapping[str, str],
    fx_ticker: str | None,
    calendar: Calendar | str,
    provider: Provider | None,
    csv_dir: Path | None,
    offline: bool,
    refresh: bool,
    cache_path: Path | None,
) -> PriceFrame:
    primary = list(tickers)
    if benchmark:
        primary.append(benchmark)

    fetch_start = _warmup_fetch_start(start, warmup_days)
    try:
        return load(
            primary,
            fetch_start,
            end,
            aux_tickers=aux_tickers,
            proxies=proxies,
            currency=currency,
            asset_currencies=asset_currencies,
            fx_ticker=fx_ticker,
            calendar=calendar,
            benchmark=benchmark,
            provider=provider,
            csv_dir=csv_dir,
            offline=offline,
            refresh=refresh,
            cache_path=cache_path,
        )
    except DoyajiError as err:
        if offline and err.code == "CACHE_MISS" and fetch_start < start:
            return load(
                primary,
                start,
                end,
                aux_tickers=aux_tickers,
                proxies=proxies,
                currency=currency,
                asset_currencies=asset_currencies,
                fx_ticker=fx_ticker,
                calendar=calendar,
                benchmark=benchmark,
                provider=provider,
                csv_dir=csv_dir,
                offline=offline,
                refresh=refresh,
                cache_path=cache_path,
            )
        raise


def _normalize_rate_spec(
    value: float | str,
    *,
    allow_rf_alias: bool,
) -> float | str:
    if isinstance(value, (int, float)):
        rate = float(value)
        if not math.isfinite(rate) or rate < -1.0:
            raise DoyajiError(
                "INVALID_RATE",
                f"Rate must be finite and >= -1.0 (got {value}).",
            )
        return rate

    cleaned = value.strip()
    if not cleaned:
        raise DoyajiError("INVALID_RATE", "Rate specification cannot be blank.")
    if allow_rf_alias and cleaned.lower() == "rf":
        return "rf"
    if cleaned.endswith("%"):
        try:
            rate = float(cleaned[:-1].strip()) / 100.0
        except ValueError as err:
            raise DoyajiError("INVALID_RATE", f"Invalid percentage rate '{value}'.") from err
        return _normalize_rate_spec(rate, allow_rf_alias=allow_rf_alias)
    try:
        return _normalize_rate_spec(float(cleaned), allow_rf_alias=allow_rf_alias)
    except ValueError:
        return cleaned.upper()


def _rate_tickers(*specs: float | str) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for spec in specs:
        if isinstance(spec, str):
            ticker = spec.strip().upper()
            if ticker and ticker != "RF" and ticker not in seen:
                seen.add(ticker)
                ordered.append(ticker)
    return tuple(ordered)


def _resolve_execution(value: Execution | str | None) -> Execution | None:
    if value is None:
        return None
    try:
        return Execution(value)
    except ValueError as err:
        raise DoyajiError(
            "INVALID_EXECUTION",
            f"Invalid execution mode '{value}'.",
            hint="Supported modes: close, next_close.",
        ) from err


def _resolve_frequency(value: Frequency | str) -> Frequency:
    try:
        return Frequency(value)
    except ValueError as err:
        raise DoyajiError(
            "INVALID_FREQUENCY",
            f"Invalid frequency '{value}'.",
            hint="Supported values: auto, daily, weekly, monthly, quarterly, yearly.",
        ) from err


def _resolve_comparison_currency(
    explicit_currency: str | None,
    named_items: Sequence[tuple[str | None, ScenarioInput]],
    all_tickers: Sequence[str],
    asset_currencies: Mapping[str, str],
) -> str:
    if explicit_currency:
        return explicit_currency.strip().upper()
    for _, item in named_items:
        if isinstance(item, PortfolioSpec) and item.currency:
            return item.currency.strip().upper()
    return infer_default_currency(all_tickers, asset_currencies)


def _collect_asset_currencies(configs: Sequence[RunConfig]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for cfg in configs:
        for ticker, ccy in cfg.asset_currencies.items():
            if ticker not in merged:
                merged[ticker] = ccy
    return merged


def _merge_asset_currencies(
    base: Mapping[str, str] | None,
    override: Mapping[str, str] | None,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    for source in (base, override):
        if not source:
            continue
        for raw_ticker, raw_ccy in source.items():
            ticker = raw_ticker.strip().upper()
            ccy = raw_ccy.strip().upper()
            if not ticker or not ccy:
                raise DoyajiError(
                    "INVALID_CURRENCY",
                    f"Invalid asset currency mapping '{raw_ticker}={raw_ccy}'.",
                )
            merged[ticker] = ccy
    return merged


def _warmup_fetch_start(start: datetime.date, warmup_days: int) -> datetime.date:
    if warmup_days <= 0:
        return start
    calendar_days = math.ceil(warmup_days * 1.6) + 20
    return start - datetime.timedelta(days=calendar_days)


def _resolve_start_index(
    frame: PriceFrame,
    start: datetime.date,
    *,
    apply_start: bool,
) -> int:
    if not apply_start or not frame.dates:
        return 0
    return bisect_left(frame.dates, start)


def _optional_tickers(*values: str | None) -> tuple[str, ...]:
    return tuple(v for v in values if v)


def _normalize_scenarios(
    scenarios: Sequence[ScenarioInput] | Mapping[str, ScenarioInput],
) -> list[tuple[str | None, ScenarioInput]]:
    if isinstance(scenarios, Mapping):
        return list(scenarios.items())
    return [(None, item) for item in scenarios]


def _collect_tickers(configs: Sequence[RunConfig]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for cfg in configs:
        for ticker in cfg.tickers:
            if ticker not in seen:
                seen.add(ticker)
                ordered.append(ticker)
    return tuple(ordered)


def _collect_proxies(configs: Sequence[RunConfig]) -> dict[str, tuple[str, ...]]:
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
