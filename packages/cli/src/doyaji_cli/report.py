from __future__ import annotations

import html
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from doyaji.models import Comparison
from doyaji_cli.render import fmt_num, fmt_pct, import_chart_dep, rolling_rows

_MONTH_LABELS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def write_html_report(comparison: Comparison, output_path: Path) -> Path:
    """Write a standalone interactive Plotly HTML tear-sheet matching JSON analytics."""
    go = import_chart_dep("plotly.graph_objects")
    subplots = import_chart_dep("plotly.subplots")

    main_chart_html = _build_main_charts_html(comparison, go, subplots)
    monthly_html = _build_monthly_heatmaps_html(comparison, go)
    corr_html = _build_correlation_heatmap_html(comparison, go)
    document = _build_html_document(comparison, main_chart_html, monthly_html, corr_html)

    dest = output_path.expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(document, encoding="utf-8")
    sys.stderr.write(f"Wrote HTML report to {dest}\n")
    return dest


def _build_html_document(
    comparison: Comparison,
    main_chart_html: str,
    monthly_html: str,
    corr_html: str,
) -> str:
    unit = f"{comparison.currency} (Real)" if comparison.real else comparison.currency
    bench_note = f", Benchmark: {comparison.benchmark}" if comparison.benchmark else ""

    return_table = _build_performance_table(comparison)
    risk_table = _build_risk_benchmark_table(comparison)
    exec_table = _build_execution_table(comparison)
    rolling_table = _build_rolling_table(comparison)
    drawdown_table = _build_top_drawdowns_table(comparison)
    provenance_html = _format_provenance_html(comparison)
    warnings_html = _format_warnings_html(comparison)

    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Doyaji Backtest Tear-Sheet</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:1200px;"
        "margin:24px auto;padding:0 20px 40px;color:#111827;background:#fff;}"
        "h1{font-size:1.45rem;margin:0 0 4px;}"
        "h2{font-size:1.05rem;margin:26px 0 10px;color:#1f2937;"
        "border-bottom:1px solid #e5e7eb;padding-bottom:6px;}"
        "p.meta{color:#6b7280;margin:0 0 18px;font-size:.92rem;}"
        ".tbl-wrap{overflow-x:auto;margin-bottom:16px;}"
        "table{width:100%;border-collapse:collapse;font-size:.81rem;white-space:nowrap;}"
        "th,td{padding:6px 7px;border-bottom:1px solid #e5e7eb;text-align:right;}"
        "th:first-child,td:first-child{text-align:left;font-weight:600;}"
        "th{background:#f9fafb;color:#374151;}"
        "tr:hover td{background:#f9fafb;}"
        ".warn{background:#fef3c7;color:#92400e;padding:10px 14px;"
        "border-radius:6px;font-size:.86rem;margin:14px 0;}"
        "footer{margin-top:26px;font-size:.82rem;color:#6b7280;line-height:1.5;}"
        "</style></head><body>"
        "<h1>Doyaji Backtest Tear-Sheet</h1>"
        f'<p class="meta">{comparison.start} .. {comparison.end} '
        f"({comparison.days} days, {html.escape(unit)}{html.escape(bench_note)})</p>"
        f"{warnings_html}"
        f"{return_table}"
        f"{risk_table}"
        f"{exec_table}"
        "<h2>Equity, Drawdown &amp; Yearly Returns</h2>"
        f"{main_chart_html}"
        f"{rolling_table}"
        f"{drawdown_table}"
        f"{monthly_html}"
        f"{corr_html}"
        f"<footer>{provenance_html}</footer>"
        "</body></html>\n"
    )


def _build_main_charts_html(comparison: Comparison, go: Any, subplots: Any) -> str:
    equity_fig = subplots.make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        subplot_titles=(
            "Cumulative Growth (NAV, Base = 1,000)",
            "Underwater Drawdown (%)",
        ),
    )

    for res in comparison.results:
        dates = [p.date.isoformat() for p in res.series]
        navs = [p.nav for p in res.series]
        dds = [p.drawdown * 100.0 for p in res.series]

        equity_fig.add_trace(
            go.Scatter(x=dates, y=navs, mode="lines", name=res.name, legendgroup=res.name),
            row=1,
            col=1,
        )
        equity_fig.add_trace(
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

    equity_fig.update_layout(
        height=640,
        template="plotly_white",
        hovermode="x unified",
        margin={"l": 56, "r": 32, "t": 44, "b": 84},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 0.0,
                "xanchor": "left",
                "y": -0.10,
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "Linear",
                        "method": "relayout",
                        "args": [{"yaxis.type": "linear"}],
                    },
                    {
                        "label": "Log",
                        "method": "relayout",
                        "args": [{"yaxis.type": "log"}],
                    },
                ],
            }
        ],
    )

    years = sorted({y for r in comparison.results for y in r.summary.yearly})
    yearly_fig = go.Figure()
    for res in comparison.results:
        yearly_fig.add_trace(
            go.Bar(
                x=years,
                y=[res.summary.yearly.get(y, 0.0) * 100.0 for y in years],
                name=res.name,
            )
        )
    yearly_fig.update_layout(
        title="Calendar-Year TWRR (%)",
        height=340,
        template="plotly_white",
        hovermode="x unified",
        barmode="group",
        margin={"l": 56, "r": 32, "t": 48, "b": 40},
    )

    equity_html = str(equity_fig.to_html(include_plotlyjs="cdn", full_html=False))
    yearly_html = str(yearly_fig.to_html(include_plotlyjs=False, full_html=False))
    return equity_html + yearly_html


def _build_monthly_heatmaps_html(comparison: Comparison, go: Any) -> str:
    blocks: list[str] = []
    for res in comparison.results:
        if not res.summary.monthly:
            continue
        years = sorted({int(k[:4]) for k in res.summary.monthly})
        z_rows: list[list[float | None]] = []
        text_rows: list[list[str]] = []

        for year in years:
            z_row: list[float | None] = []
            text_row: list[str] = []
            for month in range(1, 13):
                val = res.summary.monthly.get(f"{year:04d}-{month:02d}")
                if val is None:
                    z_row.append(None)
                    text_row.append("")
                else:
                    pct = val * 100.0
                    z_row.append(round(pct, 2))
                    text_row.append(f"{pct:+.1f}%")
            z_rows.append(z_row)
            text_rows.append(text_row)

        fig = go.Figure(
            data=go.Heatmap(
                z=z_rows,
                x=list(_MONTH_LABELS),
                y=[str(y) for y in years],
                text=text_rows,
                texttemplate="%{text}",
                textfont={"size": 10},
                zmid=0.0,
                colorscale=[[0.0, "#dc2626"], [0.5, "#f9fafb"], [1.0, "#16a34a"]],
                colorbar={"title": "%", "len": 0.85},
                hovertemplate="%{y}-%{x}: %{z:+.2f}%<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"Monthly TWRR Heatmap — {res.name}",
            height=max(240, 26 * len(years) + 110),
            template="plotly_white",
            yaxis={"autorange": "reversed", "type": "category"},
            margin={"l": 56, "r": 24, "t": 44, "b": 32},
        )
        blocks.append(str(fig.to_html(include_plotlyjs=False, full_html=False)))

    if not blocks:
        return ""
    return "<h2>Monthly Returns</h2>" + "".join(blocks)


def _build_correlation_heatmap_html(comparison: Comparison, go: Any) -> str:
    corr = comparison.correlations
    if len(corr) < 2:
        return ""

    tickers = list(corr.keys())
    z = [[corr[r][c] for c in tickers] for r in tickers]
    text = [[f"{corr[r][c]:.2f}" for c in tickers] for r in tickers]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=tickers,
            y=tickers,
            text=text,
            texttemplate="%{text}",
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            colorscale=[[0.0, "#2563eb"], [0.5, "#f9fafb"], [1.0, "#dc2626"]],
            colorbar={"title": "r"},
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Asset Daily Return Correlation Matrix",
        height=max(320, 42 * len(tickers) + 120),
        template="plotly_white",
        yaxis={"autorange": "reversed"},
        margin={"l": 72, "r": 24, "t": 48, "b": 48},
    )
    return "<h2>Asset Correlations</h2>" + str(fig.to_html(include_plotlyjs=False, full_html=False))


def _build_performance_table(comparison: Comparison) -> str:
    return _html_table(
        "Performance Summary",
        (
            "Strategy",
            "Initial",
            "Contributed",
            "Final",
            "Total",
            "CAGR",
            "TWRR",
            "XIRR",
            "Dietz",
            "Sharpe",
            "Sortino",
            "Calmar",
        ),
        [
            (
                r.name,
                f"{r.initial_capital:,.0f}",
                f"{r.net_contributed:,.0f}",
                f"{r.final_equity:,.0f}",
                fmt_pct(r.summary.total_return),
                fmt_pct(r.summary.cagr),
                fmt_pct(r.summary.twrr),
                fmt_pct(r.summary.xirr),
                fmt_pct(r.summary.dietz),
                f"{r.summary.sharpe:.2f}",
                f"{r.summary.sortino:.2f}",
                fmt_num(r.summary.calmar),
            )
            for r in comparison.results
        ],
    )


def _build_risk_benchmark_table(comparison: Comparison) -> str:
    has_bench = any(r.summary.beta is not None for r in comparison.results)
    base_headers = (
        "Strategy",
        "MDD",
        "MDD Recov",
        "Vol",
        "VaR 95%",
        "CVaR 95%",
        "Win (M)",
        "Best M",
        "Worst M",
        "Best Y",
        "Worst Y",
    )
    headers = (
        (*base_headers, "Beta", "Corr", "Alpha", "Track Err", "Info Ratio")
        if has_bench
        else base_headers
    )

    rows: list[tuple[str, ...]] = []
    for r in comparison.results:
        s = r.summary
        recov = f"{s.mdd.recovery_days}d" if s.mdd.recovery_days is not None else "Open"
        base = (
            r.name,
            fmt_pct(s.mdd.depth),
            recov,
            fmt_pct(s.volatility),
            fmt_pct(s.var_95),
            fmt_pct(s.cvar_95),
            fmt_pct(s.monthly_win_rate),
            fmt_pct(s.best_month),
            fmt_pct(s.worst_month),
            fmt_pct(s.best_year),
            fmt_pct(s.worst_year),
        )
        if has_bench:
            rows.append(
                (
                    *base,
                    fmt_num(s.beta),
                    fmt_num(s.correlation),
                    fmt_pct(s.alpha),
                    fmt_pct(s.tracking_error),
                    fmt_num(s.information_ratio),
                )
            )
        else:
            rows.append(base)
    return _html_table("Risk, Tail & Benchmark Metrics", headers, rows)


def _build_execution_table(comparison: Comparison) -> str:
    rows: list[tuple[str, ...]] = []
    for r in comparison.results:
        ex = r.execution
        if ex is None:
            continue
        weights_txt = (
            ", ".join(f"{k}:{v * 100:.1f}%" for k, v in ex.target_weights.items())
            if ex.target_weights
            else "Custom"
        )
        rebal_txt = ex.rebalance or "custom"
        if ex.drift_band is not None:
            rebal_txt += f" (band {ex.drift_band * 100:.0f}%)"
        rows.append(
            (
                r.name,
                weights_txt,
                rebal_txt,
                "Fractional" if ex.fractional else "Integer",
                f"{ex.fee_bps:g} / {ex.slippage_bps:g} bps",
                str(ex.trade_count),
                f"{ex.total_fees:,.2f}",
                fmt_pct(ex.annual_turnover),
            )
        )
    if not rows:
        return ""
    return _html_table(
        "Strategy Configuration & Execution",
        (
            "Strategy",
            "Weights",
            "Rebalance",
            "Shares",
            "Fee / Slip",
            "Trades",
            "Fees",
            "Turnover/y",
        ),
        rows,
    )


def _build_rolling_table(comparison: Comparison) -> str:
    rows = rolling_rows(comparison)
    if not rows:
        return ""
    return _html_table(
        "Rolling Window Risk",
        ("Strategy", "Window", "Windows", "Min CAGR", "P10 CAGR", "Median CAGR", "Loss Prob"),
        rows,
    )


def _build_top_drawdowns_table(comparison: Comparison) -> str:
    rows: list[tuple[str, ...]] = []
    for r in comparison.results:
        for rank, dd in enumerate(r.summary.top_drawdowns, start=1):
            rows.append(
                (
                    r.name,
                    f"#{rank}",
                    fmt_pct(dd.depth),
                    dd.peak.isoformat(),
                    dd.trough.isoformat(),
                    dd.recovery.isoformat() if dd.recovery else "Unrecovered",
                    f"{dd.recovery_days}d" if dd.recovery_days is not None else "-",
                )
            )
    if not rows:
        return ""
    return _html_table(
        "Worst Drawdown Episodes (Top 5)",
        ("Strategy", "Rank", "Depth", "Peak", "Trough", "Recovery", "Duration"),
        rows,
    )


def _html_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows
    )
    return (
        f"<h2>{html.escape(title)}</h2>"
        f'<div class="tbl-wrap"><table><thead><tr>{th}</tr></thead>'
        f"<tbody>{tr}</tbody></table></div>"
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


def _format_warnings_html(comparison: Comparison) -> str:
    items = [f"{r.name}: {w}" for r in comparison.results for w in r.warnings]
    if not items:
        return ""
    joined = "<br>".join(html.escape(i) for i in items)
    return f'<div class="warn">{joined}</div>'
