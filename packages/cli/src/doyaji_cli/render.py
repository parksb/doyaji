from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from typing import Any

import msgspec

from doyaji.cache import CacheEntry
from doyaji.models import Comparison, DoyajiError, Result


def emit_json(payload: Any) -> None:
    """Write compact UTF-8 JSON to stdout."""
    sys.stdout.write(msgspec.json.encode(payload).decode("utf-8") + "\n")


def emit_error(err: DoyajiError, *, as_json: bool) -> None:
    """Write an actionable error message to stderr as JSON or plain text."""
    if as_json:
        sys.stderr.write(msgspec.json.encode(err.to_dict()).decode("utf-8") + "\n")
        return

    sys.stderr.write(f"error [{err.code}]: {err.message}\n")
    if err.hint:
        sys.stderr.write(f"hint: {err.hint}\n")


def emit_result(
    result: Result,
    *,
    as_json: bool,
    include_series: bool = False,
    include_trades: bool = False,
    no_color: bool = False,
    plot: bool = False,
) -> None:
    """Render a single backtest Result to stdout and optional terminal chart."""
    if as_json:
        emit_json(result.compact(include_series=include_series, include_trades=include_trades))
        return

    emit_comparison(
        as_comparison(result),
        as_json=False,
        no_color=no_color,
        plot=plot,
    )


def emit_comparison(
    comparison: Comparison,
    *,
    as_json: bool,
    include_series: bool = False,
    include_trades: bool = False,
    no_color: bool = False,
    plot: bool = False,
) -> None:
    """Render a multi-strategy Comparison to stdout and optional terminal chart."""
    if as_json:
        emit_json(comparison.compact(include_series=include_series, include_trades=include_trades))
        return

    _render_comparison_tables(comparison, use_rich=_use_rich(no_color=no_color))

    if plot:
        render_terminal_plot(comparison, no_color=no_color)


def emit_cache_entries(
    entries: Sequence[CacheEntry],
    *,
    as_json: bool,
    no_color: bool = False,
) -> None:
    """Render local cache entries to stdout."""
    if as_json:
        emit_json(list(entries))
        return

    if not entries:
        sys.stdout.write("Cache is empty.\n")
        return

    headers = ("Ticker", "Rows", "First", "Last", "Covered")
    rows = [
        (
            e.ticker,
            str(e.rows),
            e.first_date.isoformat(),
            e.last_date.isoformat(),
            f"{e.covered_start.isoformat()}..{e.covered_end.isoformat()}",
        )
        for e in entries
    ]

    if _use_rich(no_color=no_color):
        _render_rich_table("Price Cache", headers, rows)
    else:
        _render_plain_table("Price Cache", headers, rows)


def render_terminal_plot(comparison: Comparison, *, no_color: bool = False) -> None:
    """Render normalized NAV growth curves directly in the terminal via plotext."""
    plt = import_chart_dep("plotext")
    plt.clear_figure()
    plt.date_form("Y-m-d")
    plt.title(f"NAV Growth ({comparison.start} .. {comparison.end})")
    plt.xlabel("Date")
    plt.ylabel("NAV (Base 1000)")

    for res in comparison.results:
        if not res.series:
            continue
        x = [p.date.isoformat() for p in res.series]
        y = [p.nav for p in res.series]
        plt.plot(x, y, label=res.name)

    if no_color or os.environ.get("NO_COLOR") is not None:
        plt.theme("clear")

    sys.stdout.write(plt.build() + "\n")


def as_comparison(result: Result) -> Comparison:
    """Wrap a single Result as a one-item Comparison for unified reporting."""
    return Comparison(
        start=result.start,
        end=result.end,
        days=result.days,
        currency=result.currency,
        real=result.real,
        benchmark=result.benchmark,
        correlations=result.correlations,
        results=[result],
    )


def rolling_rows(comparison: Comparison) -> list[tuple[str, ...]]:
    """Format rolling-window statistics across strategies for table rendering."""
    keys = sorted(
        {k for r in comparison.results for k in r.summary.rolling},
        key=lambda k: int(k[:-1]) if k.endswith("y") and k[:-1].isdigit() else 0,
    )
    rows: list[tuple[str, ...]] = []
    for res in comparison.results:
        for key in keys:
            stat = res.summary.rolling.get(key)
            if stat is None:
                continue
            rows.append(
                (
                    res.name,
                    key,
                    str(stat.windows),
                    fmt_pct(stat.min_cagr),
                    fmt_pct(stat.p10_cagr),
                    fmt_pct(stat.median_cagr),
                    fmt_pct(stat.loss_prob),
                )
            )
    return rows


def fmt_pct(value: float | None) -> str:
    """Format a fractional return as a signed percentage string."""
    return "-" if value is None else f"{value * 100:+.2f}%"


def fmt_num(value: float | None) -> str:
    """Format an optional scalar metric to two decimal places."""
    return "-" if value is None else f"{value:.2f}"


def import_chart_dep(module_name: str) -> Any:
    """Lazily import an optional chart dependency with an actionable error."""
    try:
        return importlib.import_module(module_name)
    except ImportError as err:
        raise DoyajiError(
            "MISSING_OPTIONAL_DEPENDENCY",
            f"Optional chart dependency '{module_name}' is not installed.",
            hint="Install with: uv sync --all-packages --extra charts",
        ) from err


def _use_rich(*, no_color: bool) -> bool:
    if no_color or os.environ.get("NO_COLOR") is not None or os.environ.get("TERM") == "dumb":
        return False
    return sys.stdout.isatty()


def _render_comparison_tables(comparison: Comparison, *, use_rich: bool) -> None:
    unit = f"{comparison.currency} real" if comparison.real else comparison.currency
    title = f"Backtest ({comparison.start} .. {comparison.end}, {comparison.days}d, {unit})"
    has_bench = any(r.summary.beta is not None for r in comparison.results)
    headers = _summary_headers(has_bench)
    rows = [_summary_row(r, has_benchmark=has_bench) for r in comparison.results]

    if use_rich:
        _render_rich_table(title, headers, rows)
    else:
        _render_plain_table(title, headers, rows)

    _render_yearly_section(comparison, use_rich=use_rich)
    _render_rolling_section(comparison, use_rich=use_rich)
    _emit_warnings(comparison)


def _summary_headers(has_benchmark: bool) -> tuple[str, ...]:
    base = (
        "Strategy",
        "Final",
        "CAGR",
        "TWRR",
        "XIRR",
        "Dietz",
        "MDD",
        "Vol",
        "Sharpe",
        "Sortino",
        "Calmar",
    )
    return (*base, "Beta", "Corr") if has_benchmark else base


def _summary_row(res: Result, *, has_benchmark: bool) -> tuple[str, ...]:
    s = res.summary
    base = (
        res.name,
        f"{res.final_equity:,.0f}",
        fmt_pct(s.cagr),
        fmt_pct(s.twrr),
        fmt_pct(s.xirr),
        fmt_pct(s.dietz),
        fmt_pct(s.mdd.depth),
        fmt_pct(s.volatility),
        f"{s.sharpe:.2f}",
        f"{s.sortino:.2f}",
        fmt_num(s.calmar),
    )
    if not has_benchmark:
        return base
    return (*base, fmt_num(s.beta), fmt_num(s.correlation))


def _render_yearly_section(comparison: Comparison, *, use_rich: bool) -> None:
    years = sorted({y for r in comparison.results for y in r.summary.yearly})
    if not years:
        return

    headers = ("Year", *(r.name for r in comparison.results))
    rows = [
        (year, *(fmt_pct(r.summary.yearly.get(year)) for r in comparison.results)) for year in years
    ]
    if use_rich:
        _render_rich_table("Yearly TWRR", headers, rows)
    else:
        _render_plain_table("Yearly TWRR", headers, rows)


def _render_rolling_section(comparison: Comparison, *, use_rich: bool) -> None:
    rows = rolling_rows(comparison)
    if not rows:
        return

    headers = ("Strategy", "Window", "Count", "Min CAGR", "P10 CAGR", "Median", "Loss Prob")
    if use_rich:
        _render_rich_table("Rolling Risk", headers, rows)
    else:
        _render_plain_table("Rolling Risk", headers, rows)


def _emit_warnings(comparison: Comparison) -> None:
    multi = len(comparison.results) > 1
    seen: set[tuple[str, str]] = set()
    for res in comparison.results:
        for warn in res.warnings:
            key = (res.name, warn) if multi else ("", warn)
            if key in seen:
                continue
            seen.add(key)
            prefix = f"warning ({res.name}): " if multi else "warning: "
            sys.stderr.write(f"{prefix}{warn}\n")


def _render_rich_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> None:
    from rich.console import Console
    from rich.table import Table

    table = Table(title=title, show_header=True, header_style="bold")
    for idx, col in enumerate(headers):
        table.add_column(col, justify="left" if idx == 0 else "right")
    for row in rows:
        table.add_row(*row)

    Console().print(table)


def _render_plain_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_line(cells: Sequence[str]) -> str:
        return "  ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    lines = [title, fmt_line(headers), "-" * len(fmt_line(headers)), *(fmt_line(r) for r in rows)]
    sys.stdout.write("\n".join(lines) + "\n\n")
