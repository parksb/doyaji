from __future__ import annotations

import html
import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import msgspec

from doyaji.data import CacheEntry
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
    html_path: Path | None = None,
) -> None:
    """Render a single backtest Result to stdout and optional chart/HTML outputs."""
    comparison = Comparison(
        start=result.start,
        end=result.end,
        days=result.days,
        currency=result.currency,
        real=result.real,
        benchmark=result.benchmark,
        results=[result],
    )
    if html_path is not None:
        write_html_report(comparison, html_path)

    if as_json:
        emit_json(result.compact(include_series=include_series, include_trades=include_trades))
        return

    emit_comparison(
        comparison,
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
    html_path: Path | None = None,
) -> None:
    """Render a multi-strategy Comparison to stdout and optional chart/HTML outputs."""
    if html_path is not None:
        write_html_report(comparison, html_path)

    if as_json:
        emit_json(comparison.compact(include_series=include_series, include_trades=include_trades))
        return

    if _use_rich(no_color=no_color):
        _render_rich_comparison(comparison)
    else:
        _render_plain_comparison(comparison)

    if plot:
        render_terminal_plot(comparison, no_color=no_color)


def render_terminal_plot(comparison: Comparison, *, no_color: bool = False) -> None:
    """Render normalized NAV growth curves directly in the terminal via plotext."""
    plt = _import_chart_dep("plotext")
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


def write_html_report(comparison: Comparison, output_path: Path) -> Path:
    """Write a standalone interactive Plotly HTML tear-sheet and notify stderr."""
    go = _import_chart_dep("plotly.graph_objects")
    subplots = _import_chart_dep("plotly.subplots")

    fig = subplots.make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.09,
        subplot_titles=(
            "Cumulative Growth (NAV, Base = 1,000)",
            "Underwater Drawdown (%)",
            "Calendar-Year TWRR (%)",
        ),
    )

    years = sorted({y for r in comparison.results for y in r.summary.yearly})
    for res in comparison.results:
        dates = [p.date.isoformat() for p in res.series]
        navs = [p.nav for p in res.series]
        dds = [p.drawdown * 100.0 for p in res.series]

        fig.add_trace(
            go.Scatter(x=dates, y=navs, mode="lines", name=res.name, legendgroup=res.name),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=dds,
                mode="lines",
                fill="tozeroy",
                name=res.name,
                legendgroup=res.name,
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=years,
                y=[res.summary.yearly.get(y, 0.0) * 100.0 for y in years],
                name=res.name,
                legendgroup=res.name,
                showlegend=False,
            ),
            row=3,
            col=1,
        )

    fig.update_layout(
        height=980,
        template="plotly_white",
        hovermode="x unified",
        barmode="group",
        margin={"l": 56, "r": 32, "t": 56, "b": 48},
    )

    chart_html = fig.to_html(include_plotlyjs="cdn", full_html=False)
    document = _build_html_document(comparison, chart_html)

    dest = output_path.expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(document, encoding="utf-8")
    sys.stderr.write(f"Wrote HTML report to {dest}\n")
    return dest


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


def _use_rich(*, no_color: bool) -> bool:
    if no_color or os.environ.get("NO_COLOR") is not None or os.environ.get("TERM") == "dumb":
        return False
    return sys.stdout.isatty()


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
    )
    return (*base, "Beta", "Corr") if has_benchmark else base


def _summary_row(res: Result, *, has_benchmark: bool) -> tuple[str, ...]:
    s = res.summary
    base = (
        res.name,
        f"{res.final_equity:,.0f}",
        _fmt_pct(s.cagr),
        _fmt_pct(s.twrr),
        _fmt_pct(s.xirr),
        _fmt_pct(s.dietz),
        _fmt_pct(s.mdd.depth),
        _fmt_pct(s.volatility),
        f"{s.sharpe:.2f}",
        f"{s.sortino:.2f}",
    )
    if not has_benchmark:
        return base
    return (*base, _fmt_num(s.beta), _fmt_num(s.correlation))


def _render_rich_comparison(comparison: Comparison) -> None:
    unit = f"{comparison.currency} real" if comparison.real else comparison.currency
    title = f"Backtest ({comparison.start} .. {comparison.end}, {comparison.days}d, {unit})"
    has_bench = any(r.summary.beta is not None for r in comparison.results)
    headers = _summary_headers(has_bench)
    rows = [_summary_row(r, has_benchmark=has_bench) for r in comparison.results]
    _render_rich_table(title, headers, rows)

    _render_yearly_section(comparison, use_rich=True)
    _render_rolling_section(comparison, use_rich=True)


def _render_plain_comparison(comparison: Comparison) -> None:
    unit = f"{comparison.currency} real" if comparison.real else comparison.currency
    title = f"Backtest ({comparison.start} .. {comparison.end}, {comparison.days}d, {unit})"
    has_bench = any(r.summary.beta is not None for r in comparison.results)
    headers = _summary_headers(has_bench)
    rows = [_summary_row(r, has_benchmark=has_bench) for r in comparison.results]
    _render_plain_table(title, headers, rows)

    _render_yearly_section(comparison, use_rich=False)
    _render_rolling_section(comparison, use_rich=False)


def _render_yearly_section(comparison: Comparison, *, use_rich: bool) -> None:
    years = sorted({y for r in comparison.results for y in r.summary.yearly})
    if not years:
        return

    headers = ("Year", *(r.name for r in comparison.results))
    rows = [
        (year, *(_fmt_pct(r.summary.yearly.get(year)) for r in comparison.results))
        for year in years
    ]
    if use_rich:
        _render_rich_table("Yearly TWRR", headers, rows)
    else:
        _render_plain_table("Yearly TWRR", headers, rows)


def _render_rolling_section(comparison: Comparison, *, use_rich: bool) -> None:
    keys = sorted({k for r in comparison.results for k in r.summary.rolling})
    if not keys:
        return

    headers = ("Strategy", "Window", "Count", "Min CAGR", "P10 CAGR", "Median", "Loss Prob")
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
                    _fmt_pct(stat.min_cagr),
                    _fmt_pct(stat.p10_cagr),
                    _fmt_pct(stat.median_cagr),
                    _fmt_pct(stat.loss_prob),
                )
            )

    if use_rich:
        _render_rich_table("Rolling Risk", headers, rows)
    else:
        _render_plain_table("Rolling Risk", headers, rows)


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


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:+.2f}%"


def _fmt_num(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _import_chart_dep(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as err:
        raise DoyajiError(
            "MISSING_OPTIONAL_DEPENDENCY",
            f"Optional chart dependency '{module_name}' is not installed.",
            hint="Install with: uv sync --all-packages --extra charts",
        ) from err


def _build_html_document(comparison: Comparison, chart_html: str) -> str:
    unit = f"{comparison.currency} (Real)" if comparison.real else comparison.currency
    has_bench = any(r.summary.beta is not None for r in comparison.results)
    headers = _summary_headers(has_bench)
    rows = [_summary_row(r, has_benchmark=has_bench) for r in comparison.results]

    th_cells = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr_rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows
    )
    provenance_items = _format_provenance_html(comparison)

    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Doyaji Backtest Report</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:1180px;"
        "margin:24px auto;padding:0 20px;color:#111827;background:#fff;}"
        "h1{font-size:1.35rem;margin:0 0 4px;}p.meta{color:#6b7280;margin:0 0 18px;}"
        "table{width:100%;border-collapse:collapse;font-size:.9rem;margin-bottom:24px;}"
        "th,td{padding:8px 10px;border-bottom:1px solid #e5e7eb;text-align:right;}"
        "th:first-child,td:first-child{text-align:left;font-weight:600;}"
        "th{background:#f9fafb;color:#374151;}"
        "footer{margin-top:20px;font-size:.82rem;color:#6b7280;}"
        "</style></head><body>"
        f"<h1>Doyaji Backtest Report</h1>"
        f'<p class="meta">{comparison.start} .. {comparison.end} '
        f"({comparison.days} days, {html.escape(unit)})</p>"
        f"<table><thead><tr>{th_cells}</tr></thead><tbody>{tr_rows}</tbody></table>"
        f"{chart_html}"
        f"<footer>{provenance_items}</footer>"
        "</body></html>\n"
    )


def _format_provenance_html(comparison: Comparison) -> str:
    seen: dict[str, list[str]] = {}
    for res in comparison.results:
        for ticker, segs in res.provenance.items():
            if ticker not in seen:
                seen[ticker] = segs
    if not seen:
        return ""
    parts = [
        f"<strong>{html.escape(t)}</strong>: {html.escape(' -> '.join(segs))}"
        for t, segs in sorted(seen.items())
    ]
    return "Data provenance: " + " | ".join(parts)
