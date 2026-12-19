from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from doyaji.data import Provider, load
from doyaji.engine import RunConfig, asset_only_tickers, simulate
from doyaji.metrics import asset_correlations
from doyaji.models import (
    Comparison,
    Contribution,
    DoyajiError,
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

    return simulate(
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
        simulate(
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

    asset_tickers = asset_only_tickers(frame.tickers, active_fx, active_cpi)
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
) -> RunConfig:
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
        return RunConfig(
            name=name or spec.name,
            strategy=strategy,
            tickers=_merge_tickers(list(spec.weights.keys()), tickers),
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
            currency=(currency or spec.currency).upper(),
        )

    adapted = adapt(raw, name=name, tickers=tickers)
    declared = getattr(adapted, "tickers", ())
    resolved_name = name or getattr(adapted, "name", type(adapted).__name__)

    return RunConfig(
        name=str(resolved_name),
        strategy=adapted,
        tickers=_merge_tickers(declared, tickers),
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
