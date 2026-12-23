from __future__ import annotations

import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

import cyclopts
from cyclopts import Parameter

from doyaji_cli import __version__
from doyaji_cli.commands import (
    BacktestOptions,
    ScenarioOptions,
    SortMetric,
    exec_cache_update,
    exec_compare,
    exec_init,
    exec_run,
    exec_sweep,
)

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
        "INVALID_EXECUTION",
        "INVALID_FREQUENCY",
        "INVALID_CALENDAR",
        "INVALID_CURRENCY",
        "INVALID_RATE",
        "INVALID_WARMUP",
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
    opts: Annotated[ScenarioOptions, Parameter(name="*")] | None = None,
) -> None:
    """Backtest a single inline allocation, TOML portfolio, or Python strategy."""
    resolved = opts or ScenarioOptions()
    _execute_guarded(
        lambda: exec_run(target, resolved),
        as_json=resolved.json_output,
        verbose=resolved.verbose,
    )


@app.command
def compare(
    targets: tuple[str, ...],
    *,
    opts: Annotated[ScenarioOptions, Parameter(name="*")] | None = None,
) -> None:
    """Compare two or more inline, TOML, or Python strategies on shared price data."""
    resolved = opts or ScenarioOptions()
    _execute_guarded(
        lambda: exec_compare(targets, resolved),
        as_json=resolved.json_output,
        verbose=resolved.verbose,
    )


@app.command
def sweep(
    assets: str,
    *,
    step: int = 10,
    rebalances: str = "quarterly",
    sort: SortMetric = "sharpe",
    top: int = 10,
    max_combos: int = 500,
    opts: Annotated[BacktestOptions, Parameter(name="*")] | None = None,
) -> None:
    """Sweep simplex weight grids and rebalance schedules on shared price data."""
    resolved = opts or BacktestOptions()
    _execute_guarded(
        lambda: exec_sweep(
            assets,
            step=step,
            rebalances=rebalances,
            sort=sort,
            top=top,
            max_combos=max_combos,
            opts=resolved,
        ),
        as_json=resolved.json_output,
        verbose=resolved.verbose,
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
        lambda: exec_init(path, force=force, json_output=json_output),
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
    from doyaji.cache import cache_status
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
        lambda: exec_cache_update(tickers, start=start, end=end, json_output=json_output),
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
    from doyaji.cache import clear_cache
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


def _execute_guarded(fn: Callable[[], None], *, as_json: bool, verbose: bool) -> None:
    from doyaji.models import DoyajiError
    from doyaji_cli.render import emit_error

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
