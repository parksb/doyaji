from __future__ import annotations

import datetime
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from cyclopts import Parameter

if TYPE_CHECKING:
    from doyaji.models import Contribution

_STARTER_TOML = """name = "global_60_40"
start = "2015-01-01"
initial_capital = 100000
rebalance = "quarterly"
benchmark = "SPY"
currency = "USD"

[weights]
VOO = 0.60
VGIT = 0.40
"""

SortMetric = Literal["sharpe", "cagr", "twrr", "calmar", "mdd", "volatility"]
RebalanceChoice = Literal["none", "monthly", "quarterly", "yearly"]
ExecutionChoice = Literal["close", "next_close"]
FrequencyChoice = Literal["auto", "daily", "weekly", "monthly", "quarterly", "yearly"]
CalendarChoice = Literal["union", "intersection", "benchmark"]


@dataclass(frozen=True)
class BacktestOptions:
    """Shared simulation, market data, and output flags for backtest commands."""

    start: str | None = None
    end: str | None = None
    capital: float | None = None
    fee_bps: float | None = None
    slippage_bps: float | None = None
    execution: ExecutionChoice | None = None
    rf: str | None = None
    cash_yield: str | None = None
    integer: bool = False
    monthly_add: float | None = None
    benchmark: str | None = None
    currency: str | None = None
    asset_currency: tuple[str, ...] = ()
    real: bool = False
    fx_ticker: str | None = None
    cpi_ticker: str = "FRED:CPIAUCSL"
    frequency: FrequencyChoice = "auto"
    calendar: CalendarChoice = "union"
    csv_dir: Path | None = None
    proxy: tuple[str, ...] = ()
    rolling: str | None = None
    include: str | None = None
    plot: bool = False
    html: Path | None = None
    json_output: Annotated[bool, Parameter(name="--json")] = False
    offline: bool = False
    refresh: bool = False
    no_color: bool = False
    verbose: Annotated[bool, Parameter(name=["--verbose", "-v"])] = False


@dataclass(frozen=True)
class ScenarioOptions(BacktestOptions):
    """Additional strategy and validation flags for run and compare commands."""

    rebalance: RebalanceChoice | None = None
    drift_band: float | None = None
    tickers: str | None = None
    warmup: int | None = None
    normalize: bool = False
    dry_run: bool = False
    quiet: Annotated[bool, Parameter(name=["--quiet", "-q"])] = False


def exec_run(target: str, opts: ScenarioOptions) -> None:
    """Execute the `doyaji run` command."""
    from doyaji.backtest import run as run_backtest
    from doyaji.models import Rebalance
    from doyaji_cli.render import as_comparison, emit_json, emit_result
    from doyaji_cli.spec import (
        parse_asset_currencies,
        parse_date,
        parse_include,
        parse_proxies,
        parse_rolling,
        parse_scenario,
        parse_tickers,
    )

    rebal_enum = Rebalance(opts.rebalance) if opts.rebalance is not None else None
    extra_tickers = parse_tickers(opts.tickers)
    proxy_map = parse_proxies(opts.proxy)
    asset_ccy_map = parse_asset_currencies(opts.asset_currency)
    contribution = _build_contribution(opts.monthly_add)
    label, scenario = parse_scenario(
        target,
        normalize=opts.normalize,
        rebalance=rebal_enum,
        drift_band=opts.drift_band,
        initial_capital=opts.capital,
        fee_bps=opts.fee_bps,
        slippage_bps=opts.slippage_bps,
        fractional=False if opts.integer else None,
        monthly_add=opts.monthly_add,
        benchmark=opts.benchmark,
        tickers=extra_tickers,
    )
    start_date = parse_date(opts.start)
    end_date = parse_date(opts.end)
    rolling_years = parse_rolling(opts.rolling)
    include_series, include_trades = parse_include(opts.include)

    if opts.dry_run:
        payload = {"valid": True, "scenarios": [label], "offline": opts.offline}
        if opts.json_output:
            emit_json(payload)
        elif not opts.quiet:
            sys.stdout.write(f"Validated scenario '{label}'.\n")
        return

    result = run_backtest(
        scenario,
        tickers=extra_tickers,
        proxies=proxy_map or None,
        start=start_date,
        end=end_date,
        initial_capital=opts.capital,
        fractional=False if opts.integer else None,
        fee_bps=opts.fee_bps,
        slippage_bps=opts.slippage_bps,
        execution=opts.execution,
        cash_yield=opts.cash_yield,
        contribution=contribution,
        benchmark=opts.benchmark,
        currency=opts.currency,
        asset_currencies=asset_ccy_map or None,
        real=opts.real,
        fx_ticker=opts.fx_ticker,
        cpi_ticker=opts.cpi_ticker,
        frequency=opts.frequency,
        calendar=opts.calendar,
        csv_dir=opts.csv_dir,
        rolling_years=rolling_years,
        risk_free_rate=opts.rf if opts.rf is not None else 0.0,
        warmup_days=opts.warmup,
        name=label,
        offline=opts.offline,
        refresh=opts.refresh,
    )
    if opts.html is not None:
        from doyaji_cli.report import write_html_report

        write_html_report(as_comparison(result), opts.html)

    emit_result(
        result,
        as_json=opts.json_output,
        include_series=include_series,
        include_trades=include_trades,
        no_color=opts.no_color,
        plot=opts.plot,
    )


def exec_compare(targets: tuple[str, ...], opts: ScenarioOptions) -> None:
    """Execute the `doyaji compare` command."""
    from doyaji.backtest import compare as compare_backtests
    from doyaji.models import DoyajiError, Rebalance
    from doyaji_cli.render import emit_comparison, emit_json
    from doyaji_cli.spec import (
        parse_asset_currencies,
        parse_date,
        parse_include,
        parse_proxies,
        parse_rolling,
        parse_scenario,
        parse_tickers,
    )

    if len(targets) < 2:
        raise DoyajiError(
            "EMPTY_SCENARIOS",
            "compare requires at least two targets.",
            hint='Example: doyaji compare "a=VOO:60,VGIT:40" "b=VOO:80,VGIT:20"',
        )

    rebal_enum = Rebalance(opts.rebalance) if opts.rebalance is not None else None
    extra_tickers = parse_tickers(opts.tickers)
    proxy_map = parse_proxies(opts.proxy)
    asset_ccy_map = parse_asset_currencies(opts.asset_currency)
    contribution = _build_contribution(opts.monthly_add)
    scenarios = {}
    for raw in targets:
        label, scenario = parse_scenario(
            raw,
            normalize=opts.normalize,
            rebalance=rebal_enum,
            drift_band=opts.drift_band,
            initial_capital=opts.capital,
            fee_bps=opts.fee_bps,
            slippage_bps=opts.slippage_bps,
            fractional=False if opts.integer else None,
            monthly_add=opts.monthly_add,
            benchmark=opts.benchmark,
            tickers=extra_tickers,
        )
        scenarios[_unique_label(label, scenarios)] = scenario

    start_date = parse_date(opts.start)
    end_date = parse_date(opts.end)
    rolling_years = parse_rolling(opts.rolling)
    include_series, include_trades = parse_include(opts.include)

    if opts.dry_run:
        payload = {"valid": True, "scenarios": list(scenarios.keys()), "offline": opts.offline}
        if opts.json_output:
            emit_json(payload)
        elif not opts.quiet:
            sys.stdout.write(f"Validated {len(scenarios)} scenarios.\n")
        return

    comparison = compare_backtests(
        scenarios,
        tickers=extra_tickers,
        proxies=proxy_map or None,
        start=start_date,
        end=end_date,
        initial_capital=opts.capital,
        fractional=False if opts.integer else None,
        fee_bps=opts.fee_bps,
        slippage_bps=opts.slippage_bps,
        execution=opts.execution,
        cash_yield=opts.cash_yield,
        contribution=contribution,
        benchmark=opts.benchmark,
        currency=opts.currency,
        asset_currencies=asset_ccy_map or None,
        real=opts.real,
        fx_ticker=opts.fx_ticker,
        cpi_ticker=opts.cpi_ticker,
        frequency=opts.frequency,
        calendar=opts.calendar,
        csv_dir=opts.csv_dir,
        rolling_years=rolling_years,
        risk_free_rate=opts.rf if opts.rf is not None else 0.0,
        warmup_days=opts.warmup,
        offline=opts.offline,
        refresh=opts.refresh,
    )
    if opts.html is not None:
        from doyaji_cli.report import write_html_report

        write_html_report(comparison, opts.html)

    emit_comparison(
        comparison,
        as_json=opts.json_output,
        include_series=include_series,
        include_trades=include_trades,
        no_color=opts.no_color,
        plot=opts.plot,
    )


def exec_sweep(
    assets: str,
    *,
    step: int,
    rebalances: str,
    sort: SortMetric,
    top: int,
    max_combos: int,
    opts: BacktestOptions,
) -> None:
    """Execute the `doyaji sweep` command."""
    from doyaji.backtest import sweep as run_sweep
    from doyaji.models import DoyajiError, Rebalance
    from doyaji_cli.render import emit_comparison
    from doyaji_cli.spec import (
        parse_asset_currencies,
        parse_date,
        parse_include,
        parse_proxies,
        parse_rolling,
        parse_tickers,
    )

    ticker_list = parse_tickers(assets)
    asset_ccy_map = parse_asset_currencies(opts.asset_currency)
    try:
        rebal_list = [
            Rebalance(part.strip().lower()) for part in rebalances.split(",") if part.strip()
        ]
    except ValueError as err:
        raise DoyajiError(
            "INVALID_SWEEP",
            f"Invalid rebalance value in '{rebalances}'.",
            hint="Use comma-separated values from: none, monthly, quarterly, yearly.",
        ) from err

    contribution = _build_contribution(opts.monthly_add)
    include_series, include_trades = parse_include(opts.include)
    comparison = run_sweep(
        ticker_list,
        step=step,
        rebalances=rebal_list,
        sort_by=sort,
        top=top,
        max_combos=max_combos,
        proxies=parse_proxies(opts.proxy) or None,
        start=parse_date(opts.start),
        end=parse_date(opts.end),
        initial_capital=opts.capital,
        fractional=False if opts.integer else None,
        fee_bps=opts.fee_bps,
        slippage_bps=opts.slippage_bps,
        execution=opts.execution,
        cash_yield=opts.cash_yield,
        contribution=contribution,
        benchmark=opts.benchmark,
        currency=opts.currency,
        asset_currencies=asset_ccy_map or None,
        real=opts.real,
        fx_ticker=opts.fx_ticker,
        cpi_ticker=opts.cpi_ticker,
        frequency=opts.frequency,
        calendar=opts.calendar,
        csv_dir=opts.csv_dir,
        rolling_years=parse_rolling(opts.rolling),
        risk_free_rate=opts.rf if opts.rf is not None else 0.0,
        offline=opts.offline,
        refresh=opts.refresh,
    )
    if opts.html is not None:
        from doyaji_cli.report import write_html_report

        write_html_report(comparison, opts.html)

    emit_comparison(
        comparison,
        as_json=opts.json_output,
        include_series=include_series,
        include_trades=include_trades,
        no_color=opts.no_color,
        plot=opts.plot,
    )


def exec_init(path: Path, *, force: bool, json_output: bool) -> None:
    """Write a starter TOML portfolio configuration file."""
    from doyaji.models import DoyajiError
    from doyaji_cli.render import emit_json

    if path.exists() and not force:
        raise DoyajiError(
            "CONFIG_EXISTS",
            f"File already exists: {path}",
            hint="Pass --force to overwrite or specify a different path.",
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_STARTER_TOML, encoding="utf-8")

    if json_output:
        emit_json({"created": str(path)})
    else:
        sys.stdout.write(f"Created starter portfolio config at {path}\n")


def exec_cache_update(
    tickers: tuple[str, ...],
    *,
    start: str | None,
    end: str | None,
    json_output: bool,
) -> None:
    """Refresh cached price series for given tickers or all cached tickers."""
    from doyaji.cache import cache_status
    from doyaji.data import load
    from doyaji.models import DoyajiError
    from doyaji_cli.render import emit_json
    from doyaji_cli.spec import parse_date

    entries = cache_status()
    target_tickers = list(tickers) if tickers else [e.ticker for e in entries]
    if not target_tickers:
        raise DoyajiError(
            "EMPTY_TICKERS",
            "No tickers specified and cache is empty.",
            hint="Pass tickers explicitly, e.g. `doyaji cache update VOO VGIT`.",
        )

    today = datetime.date.today()
    start_date = parse_date(start) or (
        min(e.covered_start for e in entries) if entries else datetime.date(today.year - 5, 1, 1)
    )
    end_date = parse_date(end) or today

    frame = load(target_tickers, start_date, end_date, refresh=True)
    if json_output:
        emit_json({"updated": list(frame.tickers), "rows": len(frame)})
    else:
        sys.stdout.write(f"Updated {len(frame.tickers)} tickers ({len(frame)} trading days).\n")


def _build_contribution(monthly_add: float | None) -> Contribution | None:
    if monthly_add is None or monthly_add == 0:
        return None
    from doyaji.models import Cadence, Contribution

    return Contribution(amount=monthly_add, cadence=Cadence.MONTHLY)


def _unique_label(label: str, existing: Mapping[str, object]) -> str:
    if label not in existing:
        return label
    suffix = 2
    while f"{label}_{suffix}" in existing:
        suffix += 1
    return f"{label}_{suffix}"
