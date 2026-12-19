from __future__ import annotations

import datetime
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

import cyclopts
from cyclopts import Parameter

from doyaji_cli import __version__

_VALIDATION_CODES = frozenset(
    {
        "EMPTY_WEIGHTS",
        "EMPTY_TICKERS",
        "EMPTY_SCENARIOS",
        "ZERO_WEIGHTS",
        "NEGATIVE_WEIGHT",
        "WEIGHTS_EXCEED_ONE",
        "INVALID_TICKER",
        "INVALID_CAPITAL",
        "INVALID_DATE",
        "INVALID_DATE_RANGE",
        "INVALID_DRIFT_BAND",
        "INVALID_COST",
        "INVALID_ROLLING",
        "INVALID_INCLUDE",
        "INVALID_SPEC",
        "INVALID_WEIGHT",
        "INVALID_CONFIG",
        "INVALID_STRATEGY",
        "INVALID_PROXY",
        "INVALID_SWEEP",
        "INVALID_STEP",
        "SWEEP_TOO_LARGE",
        "CONFIG_NOT_FOUND",
        "STRATEGY_FILE_NOT_FOUND",
        "STRATEGY_SYMBOL_NOT_FOUND",
    }
)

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

app = cyclopts.App(
    name="doyaji",
    version=__version__,
    help=(
        "Scriptable backtesting CLI for portfolios and custom Python strategies.\n\n"
        "Examples:\n"
        '  doyaji run "VOO:60,VGIT:40" --start 2015-01-01 --benchmark SPY\n'
        '  doyaji compare "a=VOO:60,VGIT:40" "b=VOO:80,VGIT:20" --rolling 3,5 --json\n'
        "  doyaji run examples/all_weather.toml --offline --json"
    ),
)

cache_app = cyclopts.App(name="cache", help="Inspect, update, or clear the local SQLite cache.")
app.command(cache_app)


@app.command
def run(
    target: str,
    *,
    start: str | None = None,
    end: str | None = None,
    capital: float | None = None,
    rebalance: Literal["none", "monthly", "quarterly", "yearly"] | None = None,
    drift_band: float | None = None,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
    integer: bool = False,
    monthly_add: float | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    csv_dir: Path | None = None,
    tickers: str | None = None,
    proxy: tuple[str, ...] = (),
    rolling: str | None = None,
    normalize: bool = False,
    include: str | None = None,
    plot: bool = False,
    html: Path | None = None,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
    offline: bool = False,
    refresh: bool = False,
    dry_run: bool = False,
    no_color: bool = False,
    quiet: Annotated[bool, Parameter(name=["--quiet", "-q"])] = False,
    verbose: Annotated[bool, Parameter(name=["--verbose", "-v"])] = False,
) -> None:
    """Backtest a single inline allocation, TOML portfolio, or Python strategy."""
    _execute_guarded(
        lambda: _run_impl(
            target,
            start=start,
            end=end,
            capital=capital,
            rebalance=rebalance,
            drift_band=drift_band,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            integer=integer,
            monthly_add=monthly_add,
            benchmark=benchmark,
            currency=currency,
            real=real,
            fx_ticker=fx_ticker,
            cpi_ticker=cpi_ticker,
            csv_dir=csv_dir,
            tickers=tickers,
            proxy=proxy,
            rolling=rolling,
            normalize=normalize,
            include=include,
            plot=plot,
            html=html,
            json_output=json_output,
            offline=offline,
            refresh=refresh,
            dry_run=dry_run,
            no_color=no_color,
            quiet=quiet,
        ),
        as_json=json_output,
        verbose=verbose,
    )


@app.command
def compare(
    targets: tuple[str, ...],
    *,
    start: str | None = None,
    end: str | None = None,
    capital: float | None = None,
    rebalance: Literal["none", "monthly", "quarterly", "yearly"] | None = None,
    drift_band: float | None = None,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
    integer: bool = False,
    monthly_add: float | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    csv_dir: Path | None = None,
    tickers: str | None = None,
    proxy: tuple[str, ...] = (),
    rolling: str | None = None,
    normalize: bool = False,
    include: str | None = None,
    plot: bool = False,
    html: Path | None = None,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
    offline: bool = False,
    refresh: bool = False,
    dry_run: bool = False,
    no_color: bool = False,
    quiet: Annotated[bool, Parameter(name=["--quiet", "-q"])] = False,
    verbose: Annotated[bool, Parameter(name=["--verbose", "-v"])] = False,
) -> None:
    """Compare two or more inline, TOML, or Python strategies on shared price data."""
    _execute_guarded(
        lambda: _compare_impl(
            targets,
            start=start,
            end=end,
            capital=capital,
            rebalance=rebalance,
            drift_band=drift_band,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            integer=integer,
            monthly_add=monthly_add,
            benchmark=benchmark,
            currency=currency,
            real=real,
            fx_ticker=fx_ticker,
            cpi_ticker=cpi_ticker,
            csv_dir=csv_dir,
            tickers=tickers,
            proxy=proxy,
            rolling=rolling,
            normalize=normalize,
            include=include,
            plot=plot,
            html=html,
            json_output=json_output,
            offline=offline,
            refresh=refresh,
            dry_run=dry_run,
            no_color=no_color,
            quiet=quiet,
        ),
        as_json=json_output,
        verbose=verbose,
    )


@app.command
def sweep(
    assets: str,
    *,
    step: int = 10,
    rebalances: str = "quarterly",
    sort: Literal["sharpe", "cagr", "twrr", "calmar", "mdd", "volatility"] = "sharpe",
    top: int = 10,
    max_combos: int = 500,
    start: str | None = None,
    end: str | None = None,
    capital: float | None = None,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
    integer: bool = False,
    monthly_add: float | None = None,
    benchmark: str | None = None,
    currency: str | None = None,
    real: bool = False,
    fx_ticker: str | None = None,
    cpi_ticker: str = "FRED:CPIAUCSL",
    csv_dir: Path | None = None,
    proxy: tuple[str, ...] = (),
    rolling: str | None = None,
    include: str | None = None,
    plot: bool = False,
    html: Path | None = None,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
    offline: bool = False,
    refresh: bool = False,
    no_color: bool = False,
    verbose: Annotated[bool, Parameter(name=["--verbose", "-v"])] = False,
) -> None:
    """Sweep simplex weight grids and rebalance schedules on shared price data."""
    _execute_guarded(
        lambda: _sweep_impl(
            assets,
            step=step,
            rebalances=rebalances,
            sort=sort,
            top=top,
            max_combos=max_combos,
            start=start,
            end=end,
            capital=capital,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            integer=integer,
            monthly_add=monthly_add,
            benchmark=benchmark,
            currency=currency,
            real=real,
            fx_ticker=fx_ticker,
            cpi_ticker=cpi_ticker,
            csv_dir=csv_dir,
            proxy=proxy,
            rolling=rolling,
            include=include,
            plot=plot,
            html=html,
            json_output=json_output,
            offline=offline,
            refresh=refresh,
            no_color=no_color,
        ),
        as_json=json_output,
        verbose=verbose,
    )


@app.command
def schema(
    kind: Literal["portfolio", "result", "comparison"] = "portfolio",
) -> None:
    """Print the JSON Schema for portfolio configs or JSON result payloads."""
    from doyaji.models import schema_for
    from doyaji_cli.render import emit_json

    emit_json(schema_for(kind))


@app.command
def init(
    path: Path = Path("portfolio.toml"),
    *,
    force: bool = False,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
) -> None:
    """Write a starter TOML portfolio configuration file."""
    _execute_guarded(
        lambda: _init_impl(path, force=force, json_output=json_output),
        as_json=json_output,
        verbose=False,
    )


@cache_app.command(name="status")
def cache_status_cmd(
    *,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
    no_color: bool = False,
) -> None:
    """List tickers currently stored in the local price cache."""
    from doyaji.data import cache_status
    from doyaji_cli.render import emit_cache_entries

    emit_cache_entries(cache_status(), as_json=json_output, no_color=no_color)


@cache_app.command(name="update")
def cache_update_cmd(
    tickers: tuple[str, ...] = (),
    *,
    start: str | None = None,
    end: str | None = None,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
    verbose: Annotated[bool, Parameter(name=["--verbose", "-v"])] = False,
) -> None:
    """Refresh cached price series for given tickers or all cached tickers."""
    _execute_guarded(
        lambda: _cache_update_impl(tickers, start=start, end=end, json_output=json_output),
        as_json=json_output,
        verbose=verbose,
    )


@cache_app.command(name="clear")
def cache_clear_cmd(
    tickers: tuple[str, ...] = (),
    *,
    json_output: Annotated[bool, Parameter(name="--json")] = False,
) -> None:
    """Delete cached price data for specified tickers or the entire cache."""
    from doyaji.data import clear_cache
    from doyaji_cli.render import emit_json

    deleted = clear_cache(list(tickers) if tickers else None)
    if json_output:
        emit_json({"deleted_rows": deleted})
    else:
        sys.stdout.write(f"Deleted {deleted} cached price rows.\n")


def main() -> None:
    """CLI entrypoint handling SIGINT cleanly."""
    try:
        app()
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted.\n")
        raise SystemExit(130) from None


def _run_impl(
    target: str,
    *,
    start: str | None,
    end: str | None,
    capital: float | None,
    rebalance: Literal["none", "monthly", "quarterly", "yearly"] | None,
    drift_band: float | None,
    fee_bps: float | None,
    slippage_bps: float | None,
    integer: bool,
    monthly_add: float | None,
    benchmark: str | None,
    currency: str | None,
    real: bool,
    fx_ticker: str | None,
    cpi_ticker: str,
    csv_dir: Path | None,
    tickers: str | None,
    proxy: tuple[str, ...],
    rolling: str | None,
    normalize: bool,
    include: str | None,
    plot: bool,
    html: Path | None,
    json_output: bool,
    offline: bool,
    refresh: bool,
    dry_run: bool,
    no_color: bool,
    quiet: bool,
) -> None:
    from doyaji.backtest import run as run_backtest
    from doyaji.models import Rebalance
    from doyaji_cli.render import as_comparison, emit_json, emit_result
    from doyaji_cli.spec import (
        parse_date,
        parse_include,
        parse_proxies,
        parse_rolling,
        parse_scenario,
        parse_tickers,
    )

    rebal_enum = Rebalance(rebalance) if rebalance is not None else None
    extra_tickers = parse_tickers(tickers)
    proxy_map = parse_proxies(proxy)
    label, scenario = parse_scenario(
        target,
        normalize=normalize,
        rebalance=rebal_enum,
        drift_band=drift_band,
        initial_capital=capital,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        fractional=False if integer else None,
        monthly_add=monthly_add,
        benchmark=benchmark,
        tickers=extra_tickers,
    )
    start_date = parse_date(start)
    end_date = parse_date(end)
    rolling_years = parse_rolling(rolling)
    include_series, include_trades = parse_include(include)

    if dry_run:
        payload = {"valid": True, "scenarios": [label], "offline": offline}
        if json_output:
            emit_json(payload)
        elif not quiet:
            sys.stdout.write(f"Validated scenario '{label}'.\n")
        return

    result = run_backtest(
        scenario,
        tickers=extra_tickers,
        proxies=proxy_map or None,
        start=start_date,
        end=end_date,
        initial_capital=capital,
        fractional=False if integer else None,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        benchmark=benchmark,
        currency=currency,
        real=real,
        fx_ticker=fx_ticker,
        cpi_ticker=cpi_ticker,
        csv_dir=csv_dir,
        rolling_years=rolling_years,
        name=label,
        offline=offline,
        refresh=refresh,
    )
    if html is not None:
        from doyaji_cli.report import write_html_report

        write_html_report(as_comparison(result), html)

    emit_result(
        result,
        as_json=json_output,
        include_series=include_series,
        include_trades=include_trades,
        no_color=no_color,
        plot=plot,
    )


def _compare_impl(
    targets: tuple[str, ...],
    *,
    start: str | None,
    end: str | None,
    capital: float | None,
    rebalance: Literal["none", "monthly", "quarterly", "yearly"] | None,
    drift_band: float | None,
    fee_bps: float | None,
    slippage_bps: float | None,
    integer: bool,
    monthly_add: float | None,
    benchmark: str | None,
    currency: str | None,
    real: bool,
    fx_ticker: str | None,
    cpi_ticker: str,
    csv_dir: Path | None,
    tickers: str | None,
    proxy: tuple[str, ...],
    rolling: str | None,
    normalize: bool,
    include: str | None,
    plot: bool,
    html: Path | None,
    json_output: bool,
    offline: bool,
    refresh: bool,
    dry_run: bool,
    no_color: bool,
    quiet: bool,
) -> None:
    from doyaji.backtest import compare as compare_backtests
    from doyaji.models import DoyajiError, Rebalance
    from doyaji_cli.render import emit_comparison, emit_json
    from doyaji_cli.spec import (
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

    rebal_enum = Rebalance(rebalance) if rebalance is not None else None
    extra_tickers = parse_tickers(tickers)
    proxy_map = parse_proxies(proxy)
    scenarios = {}
    for raw in targets:
        label, scenario = parse_scenario(
            raw,
            normalize=normalize,
            rebalance=rebal_enum,
            drift_band=drift_band,
            initial_capital=capital,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            fractional=False if integer else None,
            monthly_add=monthly_add,
            benchmark=benchmark,
            tickers=extra_tickers,
        )
        scenarios[_unique_label(label, scenarios)] = scenario

    start_date = parse_date(start)
    end_date = parse_date(end)
    rolling_years = parse_rolling(rolling)
    include_series, include_trades = parse_include(include)

    if dry_run:
        payload = {"valid": True, "scenarios": list(scenarios.keys()), "offline": offline}
        if json_output:
            emit_json(payload)
        elif not quiet:
            sys.stdout.write(f"Validated {len(scenarios)} scenarios.\n")
        return

    comparison = compare_backtests(
        scenarios,
        tickers=extra_tickers,
        proxies=proxy_map or None,
        start=start_date,
        end=end_date,
        initial_capital=capital,
        fractional=False if integer else None,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        benchmark=benchmark,
        currency=currency,
        real=real,
        fx_ticker=fx_ticker,
        cpi_ticker=cpi_ticker,
        csv_dir=csv_dir,
        rolling_years=rolling_years,
        offline=offline,
        refresh=refresh,
    )
    if html is not None:
        from doyaji_cli.report import write_html_report

        write_html_report(comparison, html)

    emit_comparison(
        comparison,
        as_json=json_output,
        include_series=include_series,
        include_trades=include_trades,
        no_color=no_color,
        plot=plot,
    )


def _sweep_impl(
    assets: str,
    *,
    step: int,
    rebalances: str,
    sort: Literal["sharpe", "cagr", "twrr", "calmar", "mdd", "volatility"],
    top: int,
    max_combos: int,
    start: str | None,
    end: str | None,
    capital: float | None,
    fee_bps: float | None,
    slippage_bps: float | None,
    integer: bool,
    monthly_add: float | None,
    benchmark: str | None,
    currency: str | None,
    real: bool,
    fx_ticker: str | None,
    cpi_ticker: str,
    csv_dir: Path | None,
    proxy: tuple[str, ...],
    rolling: str | None,
    include: str | None,
    plot: bool,
    html: Path | None,
    json_output: bool,
    offline: bool,
    refresh: bool,
    no_color: bool,
) -> None:
    from doyaji.backtest import sweep as run_sweep
    from doyaji.models import Cadence, Contribution, DoyajiError, Rebalance
    from doyaji_cli.render import emit_comparison
    from doyaji_cli.spec import (
        parse_date,
        parse_include,
        parse_proxies,
        parse_rolling,
        parse_tickers,
    )

    ticker_list = parse_tickers(assets)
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

    contribution = (
        Contribution(amount=monthly_add, cadence=Cadence.MONTHLY)
        if monthly_add is not None and monthly_add != 0
        else None
    )
    include_series, include_trades = parse_include(include)
    comparison = run_sweep(
        ticker_list,
        step=step,
        rebalances=rebal_list,
        sort_by=sort,
        top=top,
        max_combos=max_combos,
        proxies=parse_proxies(proxy) or None,
        start=parse_date(start),
        end=parse_date(end),
        initial_capital=capital,
        fractional=False if integer else None,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        contribution=contribution,
        benchmark=benchmark,
        currency=currency,
        real=real,
        fx_ticker=fx_ticker,
        cpi_ticker=cpi_ticker,
        csv_dir=csv_dir,
        rolling_years=parse_rolling(rolling),
        offline=offline,
        refresh=refresh,
    )
    if html is not None:
        from doyaji_cli.report import write_html_report

        write_html_report(comparison, html)

    emit_comparison(
        comparison,
        as_json=json_output,
        include_series=include_series,
        include_trades=include_trades,
        no_color=no_color,
        plot=plot,
    )


def _init_impl(path: Path, *, force: bool, json_output: bool) -> None:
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


def _cache_update_impl(
    tickers: tuple[str, ...],
    *,
    start: str | None,
    end: str | None,
    json_output: bool,
) -> None:
    from doyaji.data import cache_status, load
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


def _unique_label(label: str, existing: Mapping[str, object]) -> str:
    if label not in existing:
        return label
    suffix = 2
    while f"{label}_{suffix}" in existing:
        suffix += 1
    return f"{label}_{suffix}"


def _execute_guarded(fn: object, *, as_json: bool, verbose: bool) -> None:
    from doyaji.models import DoyajiError
    from doyaji_cli.render import emit_error

    assert callable(fn)
    try:
        fn()
    except DoyajiError as err:
        emit_error(err, as_json=as_json)
        code = 2 if err.code in _VALIDATION_CODES else 1
        raise SystemExit(code) from None
    except Exception as err:
        if verbose:
            traceback.print_exc(file=sys.stderr)
        emit_error(
            DoyajiError("INTERNAL_ERROR", str(err), hint="Re-run with --verbose for traceback."),
            as_json=as_json,
        )
        raise SystemExit(1) from None
