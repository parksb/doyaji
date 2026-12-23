from __future__ import annotations

import datetime
import html
import sys
from bisect import bisect_left
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from doyaji.models import Comparison, Result, Trade
from doyaji_cli.render import fmt_num, fmt_pct, import_chart_dep, rolling_rows

_PALETTE = (
    "#2b6cb0",
    "#e0a100",
    "#0d9488",
    "#dc2626",
    "#7c3aed",
    "#ea580c",
    "#475569",
    "#0891b2",
)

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

_PLOT_CONFIG = {
    "responsive": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

_TRADE_STYLES = {
    "buy": ("Buy", "triangle-up", "#16a34a", 7),
    "sell": ("Sell", "triangle-down", "#dc2626", 7),
    "rebalance": ("Rebalance", "diamond", "#475569", 6),
}

_REPORT_CSS = """
*{box-sizing:border-box;}
body{font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
  max-width:1520px;margin:24px auto;padding:0 24px 48px;color:#111827;background:#fff;
  -webkit-font-smoothing:antialiased;}
header.top{padding-bottom:14px;border-bottom:1px solid #e5e7eb;margin-bottom:22px;}
.title-row{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:10px;}
h1{font-size:1.38rem;font-weight:700;margin:0;letter-spacing:-0.01em;}
p.meta{color:#6b7280;margin:4px 0 0;font-size:.86rem;}
.badges{display:flex;flex-wrap:wrap;gap:14px;margin-top:10px;font-size:.82rem;color:#374151;}
.badge{display:inline-flex;align-items:center;gap:6px;font-weight:600;}
.swatch{display:inline-block;width:9px;height:9px;border-radius:50%;flex:none;}
.layout-split{display:grid;grid-template-columns:minmax(0,1fr) var(--side-w,360px);
  gap:24px;align-items:start;}
.main-col{min-width:0;display:flex;flex-direction:column;gap:18px;}
.side-col{min-width:0;display:flex;flex-direction:column;gap:20px;}
.side-col>*{min-width:0;}
.side-primary{min-width:0;display:flex;flex-direction:column;gap:20px;}
.chart-card{border:1px solid #edf0f4;border-radius:8px;padding:10px 10px 6px;background:#fff;}
.chart-summary{margin-top:6px;padding:8px 6px 2px;border-top:1px solid #f1f5f9;}
.chart-summary table{font-size:.73rem;}
.chart-summary th{background:#fafbfc;color:#64748b;padding:4px 6px;font-weight:600;}
.chart-summary td{padding:3.5px 6px;}
.chart-summary tr.strat-row{cursor:pointer;user-select:none;transition:opacity .12s ease;}
.chart-summary tr.strat-row:hover td{background:#f1f5f9;}
.chart-summary tr.strat-row.off{opacity:.38;}
.chart-summary tr.strat-row.off .kv-name{text-decoration:line-through;color:#6b7280;}
.chart-toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;
  justify-content:flex-start;padding:0 2px;}
.ctrl-group{display:inline-flex;align-items:center;gap:6px;font-size:11px;color:#6b7280;}
.seg{display:inline-flex;border:1px solid #d1d5db;border-radius:5px;
  overflow:hidden;background:#fff;}
.seg button{appearance:none;border:0;border-right:1px solid #d1d5db;background:#fff;color:#4b5563;
  font:500 11px/1 system-ui,-apple-system,sans-serif;padding:4px 9px;cursor:pointer;}
.seg button:last-child{border-right:0;}
.seg button:hover{background:#f3f4f6;color:#111827;}
.seg button.active{background:#f1f5f9;color:#111827;font-weight:600;}
h2{font-size:.94rem;font-weight:700;margin:0 0 8px;color:#111827;
  border-bottom:1px solid #e5e7eb;padding-bottom:5px;}
.wide-block{margin-bottom:20px;}
.tbl-wrap{overflow-x:auto;}
table{width:100%;border-collapse:collapse;font-size:.78rem;font-variant-numeric:tabular-nums;}
th,td{padding:3.5px 6px;border-bottom:1px solid #f1f5f9;text-align:right;white-space:nowrap;}
th:first-child,td:first-child{text-align:left;}
td:first-child{color:#374151;}
th{background:#f8fafc;color:#374151;font-weight:600;border-bottom:1px solid #e2e8f0;padding:6px;}
tr:hover td{background:#f8fafc;}
tr.sep td{padding:0;height:1px;background:#e2e8f0;border-bottom:none;}
tr.sep:hover td{background:#e2e8f0;}
.kv-name{display:inline-flex;align-items:center;gap:6px;font-weight:600;color:#111827;}
.weights-list{margin:0;padding:0;list-style:none;font-size:.78rem;color:#374151;}
.weights-list li{padding:5px 0;border-bottom:1px solid #f1f5f9;line-height:1.45;}
.warn{background:#fef3c7;color:#92400e;padding:10px 14px;
  border-radius:6px;font-size:.84rem;margin:0 0 18px;}
footer{margin-top:28px;padding-top:14px;border-top:1px solid #e5e7eb;
  font-size:.78rem;color:#6b7280;line-height:1.55;}
@media(max-width:1120px){.layout-split{grid-template-columns:1fr;}
  .side-col{display:contents;}.side-primary{order:-1;}.main-col{order:0;}
  .side-col>:not(.side-primary){order:1;}}
@media print{body{margin:0;padding:12px;}.chart-card{break-inside:avoid;}}
"""


def write_html_report(comparison: Comparison, output_path: Path) -> Path:
    """Write a standalone interactive Plotly HTML tear-sheet matching JSON analytics."""
    go = import_chart_dep("plotly.graph_objects")
    colors = {res.name: _color_for(idx) for idx, res in enumerate(comparison.results)}

    charts_html = _build_charts_stack_html(comparison, colors, go)
    document = _build_html_document(comparison, colors, charts_html)

    dest = output_path.expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(document, encoding="utf-8")
    sys.stderr.write(f"Wrote HTML report to {dest}\n")
    return dest


def _build_html_document(
    comparison: Comparison,
    colors: dict[str, str],
    charts_html: str,
) -> str:
    unit = f"{comparison.currency} (Real)" if comparison.real else comparison.currency
    bar_freq = _comparison_bar_frequency(comparison)
    freq_note = f", {_bar_freq_adjective(bar_freq)}" if bar_freq != "daily" else ""
    bench_note = f", Benchmark: {comparison.benchmark}" if comparison.benchmark else ""
    rf_val = next(
        (
            r.execution.risk_free_rate
            for r in comparison.results
            if r.execution and r.execution.risk_free_rate
        ),
        None,
    )
    rf_note = f", RF: {rf_val}" if rf_val else ""
    warnings_html = _format_warnings_html(comparison)
    provenance_html = _format_provenance_html(comparison)
    badges_html = _format_strategy_badges(comparison, colors)

    if len(comparison.results) <= 4:
        body_html = _build_split_body(comparison, colors, charts_html)
    else:
        body_html = _build_wide_body(comparison, colors, charts_html)

    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Doyaji Backtest Tear-Sheet</title>"
        f"<style>{_REPORT_CSS}</style></head><body>"
        '<header class="top">'
        '<div class="title-row">'
        "<h1>Doyaji Backtest Tear-Sheet</h1>"
        f'<p class="meta">{comparison.start} to {comparison.end} '
        f"({comparison.days:,} days{html.escape(freq_note)}, {html.escape(unit)}"
        f"{html.escape(bench_note)}{html.escape(rf_note)})</p>"
        "</div>"
        f"{badges_html}"
        "</header>"
        f"{warnings_html}"
        f"{body_html}"
        f"<footer>{provenance_html}</footer>"
        "</body></html>\n"
    )


def _build_split_body(
    comparison: Comparison,
    colors: dict[str, str],
    charts_html: str,
) -> str:
    primary_sections = [
        _build_weights_block(comparison, colors),
        _build_sidebar_metrics_table(comparison, colors),
    ]
    primary_inner = "".join(section for section in primary_sections if section)
    primary_html = f'<div class="side-primary">{primary_inner}</div>' if primary_inner else ""
    secondary_sections = [
        _build_rolling_table(comparison),
        _build_top_drawdowns_table(comparison),
        _build_eoy_table(comparison, colors),
    ]
    sidebar_html = primary_html + "".join(section for section in secondary_sections if section)
    count = len(comparison.results)
    side_width = 560 if count == 4 else (480 if count == 3 else 420)
    return (
        f'<div class="layout-split" style="--side-w:{side_width}px">'
        f'<div class="main-col">{charts_html}</div>'
        f'<aside class="side-col">{sidebar_html}</aside>'
        "</div>"
    )


def _build_wide_body(
    comparison: Comparison,
    colors: dict[str, str],
    charts_html: str,
) -> str:
    top_tables = "".join(
        f'<section class="wide-block">{tbl}</section>'
        for tbl in (
            _build_execution_table(comparison, colors),
            _build_performance_table(comparison, colors),
            _build_risk_benchmark_table(comparison, colors),
        )
        if tbl
    )
    bottom_tables = "".join(
        f'<section class="wide-block">{tbl}</section>'
        for tbl in (
            _build_rolling_table(comparison),
            _build_top_drawdowns_table(comparison),
        )
        if tbl
    )
    return f'{top_tables}<div class="main-col">{charts_html}</div>{bottom_tables}'


def _build_charts_stack_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> str:
    returns_html, returns_trades = _build_returns_chart_html(comparison, colors, go)
    vm_html, vm_trades = _build_vol_matched_chart_html(comparison, colors, go)
    dd_html, dd_trades = _build_drawdown_chart_html(comparison, colors, go)
    yearly_html = _build_yearly_chart_html(comparison, colors, go)
    rolling_html = _build_rolling_cagr_chart_html(comparison, colors, go)
    risk_html = _build_risk_return_chart_html(comparison, colors, go)
    dist_html = _build_monthly_dist_chart_html(comparison, colors, go)

    has_trades = bool(returns_trades or vm_trades or dd_trades)
    scale_targets: list[tuple[str, str, str]] = [
        (
            "doyaji-returns-chart",
            "Cumulative Returns (%)",
            "Cumulative Returns (Log, 1x Base)",
        )
    ]
    if vm_html:
        scale_targets.append(
            (
                "doyaji-vol-matched-chart",
                "Cumulative Returns (Volatility Matched)",
                "Cumulative Returns (Volatility Matched, Log)",
            )
        )

    sync_ids = ["doyaji-returns-chart"]
    if vm_html:
        sync_ids.append("doyaji-vol-matched-chart")
    sync_ids.append("doyaji-drawdown-chart")
    if rolling_html:
        sync_ids.append("doyaji-rolling-chart")

    chart_ids = ["doyaji-returns-chart"]
    if vm_html:
        chart_ids.append("doyaji-vol-matched-chart")
    chart_ids.append("doyaji-drawdown-chart")
    if yearly_html:
        chart_ids.append("doyaji-yearly-chart")
    if rolling_html:
        chart_ids.append("doyaji-rolling-chart")
    if risk_html:
        chart_ids.append("doyaji-risk-return-chart")
    if dist_html:
        chart_ids.append("doyaji-monthly-dist-chart")

    toolbar_html = _chart_toolbar_html(has_trades=has_trades)
    script_html = _chart_script_html(scale_targets, chart_ids, sync_ids)

    parts = [
        toolbar_html,
        _wrap_chart(returns_html),
        _wrap_chart(vm_html),
        _wrap_chart(dd_html),
        _wrap_chart(yearly_html),
        _wrap_chart(rolling_html),
        _wrap_chart(risk_html),
        _wrap_chart(dist_html),
    ]
    parts.extend(
        _wrap_chart(block, strategy_idx=idx)
        for idx, block in _build_monthly_heatmaps(comparison, go)
    )
    corr_block = _build_correlation_heatmap(comparison, go)
    if corr_block:
        parts.append(_wrap_chart(corr_block))
    parts.append(script_html)
    return "".join(part for part in parts if part)


def _chart_toolbar_html(*, has_trades: bool) -> str:
    trades_group = (
        '<div class="ctrl-group">'
        "<span>Markers</span>"
        '<div class="seg" role="group" aria-label="Trades">'
        '<button type="button" class="active" onclick="doyajiTrades(this,false)">'
        "Trades: Off</button>"
        '<button type="button" onclick="doyajiTrades(this,true)">Trades: On</button>'
        "</div></div>"
        if has_trades
        else ""
    )
    return (
        '<div class="chart-toolbar">'
        '<div class="ctrl-group">'
        "<span>Scale</span>"
        '<div class="seg" role="group" aria-label="Scale">'
        '<button type="button" class="active" onclick="doyajiScale(this,\'linear\')">'
        "Linear</button>"
        '<button type="button" onclick="doyajiScale(this,\'log\')">Log</button>'
        "</div></div>"
        f"{trades_group}"
        "</div>"
    )


def _chart_script_html(
    scale_targets: Sequence[tuple[str, str, str]],
    chart_ids: Sequence[str],
    sync_ids: Sequence[str],
) -> str:
    scale_js = ",".join(
        f"{{id:'{cid}',lin:'<b>{lin}</b>',log:'<b>{log}</b>'}}" for cid, lin, log in scale_targets
    )
    charts_js = ",".join(f"'{cid}'" for cid in chart_ids)
    sync_js = ",".join(f"'{cid}'" for cid in sync_ids)
    return (
        "<script>"
        f"var _doyajiScaleTargets=[{scale_js}];"
        f"var _doyajiChartIds=[{charts_js}];"
        f"var _doyajiSyncIds=[{sync_js}];"
        "var _doyajiPctCache={},_doyajiScaleMode='linear',"
        "_doyajiShowTrades=false,_doyajiHidden={};"
        "function _doyajiActive(btn){"
        "btn.parentElement.querySelectorAll('button').forEach(b=>b.classList.remove('active'));"
        "btn.classList.add('active');}"
        "function _doyajiApplyVisibility(gd){"
        "if(!gd||!gd.data)return;"
        "var idxs=[],vis=[],leg=[];"
        "gd.data.forEach(function(tr,i){"
        "if(!tr.meta||tr.meta.s===undefined)return;"
        "var on=!_doyajiHidden[tr.meta.s];"
        "var show=tr.meta.t?(on&&_doyajiShowTrades):on;"
        "idxs.push(i);vis.push(show?true:false);leg.push(tr.meta.t?show:false);"
        "});"
        "if(idxs.length)Plotly.restyle(gd,{visible:vis,showlegend:leg},idxs);}"
        "function doyajiScale(btn,mode){_doyajiActive(btn);"
        "if(mode===_doyajiScaleMode)return;"
        "var isLog=mode==='log';"
        "_doyajiScaleTargets.forEach(function(cfg){"
        "var gd=document.getElementById(cfg.id);if(!gd)return;"
        "if(!_doyajiPctCache[cfg.id]){_doyajiPctCache[cfg.id]=gd.data.map(t=>Array.from(t.y||[]));}"
        "var base=_doyajiPctCache[cfg.id];"
        "var nextY=isLog?base.map(arr=>arr.map(v=>Math.max(1e-6,1+v/100))):base;"
        "var indices=gd.data.map((_,i)=>i);"
        "var hover=gd.data.map(t=>t.mode==='markers'?'%{text}<extra></extra>':"
        "(isLog?'%{y:.2f}x<extra>'+t.name+'</extra>':'%{y:+.2f}%<extra>'+t.name+'</extra>'));"
        "Plotly.restyle(gd,{y:nextY,hovertemplate:hover},indices);"
        "Plotly.relayout(gd,{'yaxis.type':mode,'yaxis.ticksuffix':isLog?'x':'%',"
        "'title.text':isLog?cfg.log:cfg.lin,'shapes[0].y0':isLog?1:0,'shapes[0].y1':isLog?1:0});"
        "});_doyajiScaleMode=mode;}"
        "function doyajiTrades(btn,show){_doyajiActive(btn);"
        "_doyajiShowTrades=show;"
        "_doyajiChartIds.forEach(function(id){"
        "_doyajiApplyVisibility(document.getElementById(id));});}"
        "function doyajiToggleStrategy(idx){"
        "var nextHidden=!_doyajiHidden[idx];"
        "_doyajiHidden[idx]=nextHidden;"
        "document.querySelectorAll('[data-strategy-row=\"'+idx+'\"]').forEach(function(row){"
        "row.classList.toggle('off',nextHidden);"
        "row.setAttribute('aria-pressed',nextHidden?'false':'true');});"
        "_doyajiChartIds.forEach(function(id){"
        "_doyajiApplyVisibility(document.getElementById(id));});"
        "document.querySelectorAll('[data-strategy-idx=\"'+idx+'\"]').forEach(function(el){"
        "el.style.display=nextHidden?'none':'';});}"
        "function _doyajiEnsureLine(gd){"
        "var svgs=gd.querySelectorAll('svg.main-svg');"
        "if(!svgs.length)return null;"
        "var svg=svgs[svgs.length-1];"
        "var line=svg.querySelector('line.doyaji-sync-line');"
        "if(!line){"
        "line=document.createElementNS('http://www.w3.org/2000/svg','line');"
        "line.setAttribute('class','doyaji-sync-line');"
        "line.setAttribute('stroke','#64748b');"
        "line.setAttribute('stroke-width','1');"
        "line.setAttribute('stroke-dasharray','4,3');"
        "line.setAttribute('pointer-events','none');"
        "line.style.display='none';"
        "svg.appendChild(line);}"
        "return line;}"
        "function _doyajiHideSyncLines(){"
        "_doyajiSyncIds.forEach(function(id){"
        "var gd=document.getElementById(id);if(!gd)return;"
        "gd.querySelectorAll('line.doyaji-sync-line').forEach(function(l){l.style.display='none';});"
        "});}"
        "function _doyajiShowSyncLines(srcId,xVal){"
        "_doyajiSyncIds.forEach(function(id){"
        "var gd=document.getElementById(id);if(!gd||!gd._fullLayout)return;"
        "var line=_doyajiEnsureLine(gd);if(!line)return;"
        "if(id===srcId){line.style.display='none';return;}"
        "var xa=gd._fullLayout.xaxis,ya=gd._fullLayout.yaxis;"
        "if(!xa||!ya||typeof xa.d2p!=='function'){line.style.display='none';return;}"
        "var px=xa.d2p(xVal);"
        "if(!isFinite(px)||px<0||px>xa._length){line.style.display='none';return;}"
        "var xPos=xa._offset+px;"
        "line.setAttribute('x1',xPos);line.setAttribute('x2',xPos);"
        "line.setAttribute('y1',ya._offset);line.setAttribute('y2',ya._offset+ya._length);"
        "line.style.display='';});}"
        "(function _doyajiInitSync(tries){"
        "var ready=true;"
        "_doyajiSyncIds.forEach(function(id){"
        "var gd=document.getElementById(id);"
        "if(!gd||typeof gd.on!=='function'){ready=false;return;}"
        "if(gd._doyajiSyncBound)return;"
        "gd._doyajiSyncBound=true;"
        "gd.on('plotly_hover',function(ev){"
        "if(!ev||!ev.points||!ev.points.length)return;"
        "_doyajiShowSyncLines(id,ev.points[0].x);});"
        "gd.on('plotly_unhover',_doyajiHideSyncLines);"
        "gd.on('plotly_relayout',_doyajiHideSyncLines);"
        "gd.addEventListener('mouseleave',_doyajiHideSyncLines);"
        "});"
        "if(!ready&&tries<40)setTimeout(function(){_doyajiInitSync(tries+1);},100);"
        "})(0);"
        "</script>"
    )


def _build_returns_chart_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> tuple[str, list[int]]:
    fig = go.Figure()
    for idx, res in enumerate(comparison.results):
        color = colors[res.name]
        fig.add_trace(
            go.Scatter(
                x=[p.date.isoformat() for p in res.series],
                y=[(p.nav / 1000.0 - 1.0) * 100.0 for p in res.series],
                mode="lines",
                name=res.name,
                meta={"s": idx, "t": 0},
                showlegend=False,
                line={"color": color, "width": 1.8},
                hovertemplate="%{y:+.2f}%<extra>" + html.escape(res.name) + "</extra>",
            )
        )

    trade_indices = _add_trade_marker_traces(
        fig,
        comparison.results,
        go,
        y_by_date=lambda res: {p.date: (p.nav / 1000.0 - 1.0) * 100.0 for p in res.series},
    )

    fig.add_hline(y=0.0, line_width=1, line_dash="dot", line_color="#94a3b8")

    layout = _base_layout("Cumulative Returns (%)", height=330, bottom=30)
    layout["yaxis"]["ticksuffix"] = "%"
    fig.update_layout(**layout)
    chart_html = str(
        fig.to_html(
            include_plotlyjs="cdn",
            full_html=False,
            div_id="doyaji-returns-chart",
            config=_PLOT_CONFIG,
        )
    )
    summary_html = _chart_summary_table(
        ("Strategy", "Total Return", "CAGR", "TWRR", "XIRR", "Final Equity"),
        [
            (
                _strategy_cell(r.name, colors[r.name]),
                html.escape(fmt_pct(r.summary.total_return)),
                html.escape(fmt_pct(r.summary.cagr)),
                html.escape(fmt_pct(r.summary.twrr)),
                html.escape(fmt_pct(r.summary.xirr)),
                html.escape(f"{r.final_equity:,.0f}"),
            )
            for r in comparison.results
        ],
        strategy_indices=range(len(comparison.results)),
    )
    return chart_html + summary_html, trade_indices


def _build_vol_matched_chart_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> tuple[str, list[int]]:
    target_vol = _reference_volatility(comparison)
    if len(comparison.results) < 2 or target_vol <= 0.0:
        return "", []

    vm_series: dict[str, list[float]] = {}
    fig = go.Figure()
    for idx, res in enumerate(comparison.results):
        color = colors[res.name]
        ys = _vol_matched_returns_pct(res, target_vol)
        vm_series[res.name] = ys
        fig.add_trace(
            go.Scatter(
                x=[p.date.isoformat() for p in res.series],
                y=ys,
                mode="lines",
                name=res.name,
                meta={"s": idx, "t": 0},
                showlegend=False,
                line={"color": color, "width": 1.8},
                hovertemplate="%{y:+.2f}%<extra>" + html.escape(res.name) + "</extra>",
            )
        )

    trade_indices = _add_trade_marker_traces(
        fig,
        comparison.results,
        go,
        y_by_date=lambda res: {
            p.date: y for p, y in zip(res.series, vm_series[res.name], strict=True)
        },
    )

    fig.add_hline(y=0.0, line_width=1, line_dash="dot", line_color="#94a3b8")

    layout = _base_layout("Cumulative Returns (Volatility Matched)", height=280, bottom=30)
    layout["yaxis"]["ticksuffix"] = "%"
    fig.update_layout(**layout)
    chart_html = str(
        fig.to_html(
            include_plotlyjs=False,
            full_html=False,
            div_id="doyaji-vol-matched-chart",
            config=_PLOT_CONFIG,
        )
    )
    summary_rows = [
        _vol_matched_summary_row(res, colors[res.name], vm_series[res.name], target_vol)
        for res in comparison.results
    ]
    summary_html = _chart_summary_table(
        ("Strategy", "Raw Vol", "Target Vol", "Scale", "Matched Return", "Matched CAGR"),
        summary_rows,
        strategy_indices=range(len(comparison.results)),
    )
    return chart_html + summary_html, trade_indices


def _vol_matched_summary_row(
    res: Result,
    color: str,
    vm_pcts: Sequence[float],
    target_vol: float,
) -> tuple[str, ...]:
    raw_vol = res.summary.volatility
    scale = (target_vol / raw_vol) if raw_vol > 0.0 else 1.0
    matched_ret = (vm_pcts[-1] / 100.0) if vm_pcts else 0.0
    growth = 1.0 + matched_ret
    matched_cagr = (growth ** (365.0 / res.days) - 1.0) if res.days > 0 and growth > 0.0 else 0.0
    return (
        _strategy_cell(res.name, color),
        html.escape(_fmt_rate(raw_vol)),
        html.escape(_fmt_rate(target_vol)),
        html.escape(f"{scale:.2f}x"),
        html.escape(fmt_pct(matched_ret)),
        html.escape(fmt_pct(matched_cagr)),
    )


def _reference_volatility(comparison: Comparison) -> float:
    if comparison.benchmark:
        bench_upper = comparison.benchmark.upper()
        for res in comparison.results:
            if res.name.upper() == bench_upper and res.summary.volatility > 0.0:
                return res.summary.volatility
    return max((r.summary.volatility for r in comparison.results), default=0.0)


def _vol_matched_returns_pct(res: Result, target_vol: float) -> list[float]:
    if not res.series:
        return []
    vol = res.summary.volatility
    scale = (target_vol / vol) if vol > 0.0 else 1.0
    compounded = 1.0
    out = [0.0]
    for i in range(1, len(res.series)):
        prev_nav = res.series[i - 1].nav
        cur_nav = res.series[i].nav
        daily_ret = (cur_nav / prev_nav - 1.0) if prev_nav > 0.0 else 0.0
        scaled = max(-0.999, daily_ret * scale)
        compounded *= 1.0 + scaled
        out.append((compounded - 1.0) * 100.0)
    return out


def _build_risk_return_chart_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> str:
    if len(comparison.results) < 2:
        return ""

    vols = [r.summary.volatility * 100.0 for r in comparison.results]
    cagrs = [r.summary.cagr * 100.0 for r in comparison.results]
    max_vol = max(max(vols, default=10.0) * 1.18, 5.0)
    min_cagr = min(0.0, min(cagrs, default=0.0) * 1.15)
    max_cagr = max(max(cagrs, default=10.0) * 1.22, 5.0)

    fig = go.Figure()
    for sharpe in (0.5, 1.0, 1.5):
        end_x = min(max_vol, max_cagr / sharpe) if sharpe > 0 else max_vol
        end_y = end_x * sharpe
        if end_x <= 0.5:
            continue
        fig.add_trace(
            go.Scatter(
                x=[0.0, end_x],
                y=[0.0, end_y],
                mode="lines",
                line={"color": "#e2e8f0", "width": 1, "dash": "dot"},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_annotation(
            x=end_x,
            y=end_y,
            text=f"Sharpe {sharpe:.1f}",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"size": 9.5, "color": "#94a3b8"},
        )

    for idx, res in enumerate(comparison.results):
        s = res.summary
        color = colors[res.name]
        hover = (
            f"<b>{html.escape(res.name)}</b><br>"
            f"CAGR: {fmt_pct(s.cagr)}<br>"
            f"Volatility: {_fmt_rate(s.volatility)}<br>"
            f"MDD: {fmt_pct(s.mdd.depth)}<br>"
            f"Sharpe: {s.sharpe:.2f} | Sortino: {s.sortino:.2f}"
        )
        fig.add_trace(
            go.Scatter(
                x=[s.volatility * 100.0],
                y=[s.cagr * 100.0],
                mode="markers+text",
                name=res.name,
                meta={"s": idx, "t": 0},
                showlegend=False,
                text=[res.name],
                textposition="top center",
                textfont={"size": 10.5, "color": "#1f2937"},
                marker={
                    "size": 11,
                    "color": color,
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                hovertemplate=hover + "<extra></extra>",
            )
        )

    layout = _base_layout("Risk vs. Return (Volatility vs. CAGR)", height=270, bottom=44)
    layout["hovermode"] = "closest"
    layout["xaxis"]["title"] = {
        "text": "Annualized Volatility (%)",
        "font": {"size": 10.5, "color": "#6b7280"},
    }
    layout["xaxis"]["ticksuffix"] = "%"
    layout["xaxis"]["range"] = [0.0, max_vol]
    layout["yaxis"]["title"] = {"text": "CAGR (%)", "font": {"size": 10.5, "color": "#6b7280"}}
    layout["yaxis"]["ticksuffix"] = "%"
    layout["yaxis"]["range"] = [min_cagr, max_cagr]
    fig.update_layout(**layout)
    chart_html = str(
        fig.to_html(
            include_plotlyjs=False,
            full_html=False,
            div_id="doyaji-risk-return-chart",
            config=_PLOT_CONFIG,
        )
    )
    summary_html = _chart_summary_table(
        ("Strategy", "CAGR", "Volatility", "Sharpe", "Sortino", "Calmar"),
        [
            (
                _strategy_cell(r.name, colors[r.name]),
                html.escape(fmt_pct(r.summary.cagr)),
                html.escape(_fmt_rate(r.summary.volatility)),
                html.escape(f"{r.summary.sharpe:.2f}"),
                html.escape(f"{r.summary.sortino:.2f}"),
                html.escape(fmt_num(r.summary.calmar)),
            )
            for r in comparison.results
        ],
        strategy_indices=range(len(comparison.results)),
    )
    return chart_html + summary_html


def _add_trade_marker_traces(
    fig: Any,
    results: Sequence[Result],
    go: Any,
    *,
    y_by_date: Callable[[Result], dict[datetime.date, float]],
) -> list[int]:
    trade_indices: list[int] = []
    multi = len(results) > 1

    for idx, res in enumerate(results):
        if not res.trades:
            continue
        grouped = _group_trades_by_kind(res.name, res.trades, y_by_date(res))
        for kind in ("buy", "sell", "rebalance"):
            xs, ys, texts = grouped[kind]
            if not xs:
                continue
            label, symbol, marker_color, size = _TRADE_STYLES[kind]
            trace_name = f"{label} ({res.name})" if multi else label
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    name=trace_name,
                    meta={"s": idx, "t": 1},
                    legendgroup=f"trades-{kind}",
                    showlegend=False,
                    visible=False,
                    text=texts,
                    hovertemplate="%{text}<extra></extra>",
                    marker={
                        "symbol": symbol,
                        "size": size,
                        "color": marker_color,
                        "line": {"color": "#ffffff", "width": 0.7},
                    },
                )
            )
            trade_indices.append(len(fig.data) - 1)

    return trade_indices


def _group_trades_by_kind(
    strategy_name: str,
    trades: Sequence[Trade],
    nav_by_date: dict[datetime.date, float],
) -> dict[str, tuple[list[str], list[float], list[str]]]:
    by_date: dict[datetime.date, list[Trade]] = {}
    for trade in trades:
        if trade.date in nav_by_date:
            by_date.setdefault(trade.date, []).append(trade)

    buckets: dict[str, tuple[list[str], list[float], list[str]]] = {
        "buy": ([], [], []),
        "sell": ([], [], []),
        "rebalance": ([], [], []),
    }
    for trade_date in sorted(by_date):
        day_trades = by_date[trade_date]
        sides = {t.side for t in day_trades}
        kind = "rebalance" if len(sides) > 1 else next(iter(sides))
        xs, ys, texts = buckets[kind]
        xs.append(trade_date.isoformat())
        ys.append(nav_by_date[trade_date])
        texts.append(_format_trade_hover(strategy_name, trade_date, kind, day_trades))

    return buckets


def _format_trade_hover(
    strategy_name: str,
    trade_date: datetime.date,
    kind: str,
    day_trades: Sequence[Trade],
) -> str:
    label = _TRADE_STYLES[kind][0]
    header = f"<b>{html.escape(strategy_name)} - {label} ({trade_date.isoformat()})</b>"
    lines = [
        f"{t.side.upper()} {t.shares:,.2f} {html.escape(t.ticker)} @ {t.price:,.2f}"
        for t in day_trades[:6]
    ]
    if len(day_trades) > 6:
        lines.append(f"... (+{len(day_trades) - 6} more)")
    return header + "<br>" + "<br>".join(lines)


def _build_drawdown_chart_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> tuple[str, list[int]]:
    fig = go.Figure()
    for idx, res in enumerate(comparison.results):
        color = colors[res.name]
        fig.add_trace(
            go.Scatter(
                x=[p.date.isoformat() for p in res.series],
                y=[p.drawdown * 100.0 for p in res.series],
                mode="lines",
                fill="tozeroy",
                fillcolor=_hex_to_rgba(color, 0.14),
                line={"color": color, "width": 1.4},
                name=res.name,
                meta={"s": idx, "t": 0},
                showlegend=False,
                hovertemplate="%{y:.2f}%<extra>" + html.escape(res.name) + "</extra>",
            )
        )

    trade_indices = _add_trade_marker_traces(
        fig,
        comparison.results,
        go,
        y_by_date=lambda res: {p.date: p.drawdown * 100.0 for p in res.series},
    )

    layout = _base_layout("Underwater Drawdown (%)", height=235)
    layout["yaxis"]["ticksuffix"] = "%"
    layout["yaxis"]["zerolinecolor"] = "#94a3b8"
    fig.update_layout(**layout)
    chart_html = str(
        fig.to_html(
            include_plotlyjs=False,
            full_html=False,
            div_id="doyaji-drawdown-chart",
            config=_PLOT_CONFIG,
        )
    )
    summary_html = _chart_summary_table(
        ("Strategy", "Max Drawdown", "Peak", "Recovery", "Avg DD", "Longest DD"),
        [
            (
                _strategy_cell(r.name, colors[r.name]),
                html.escape(fmt_pct(r.summary.mdd.depth)),
                html.escape(r.summary.mdd.peak.isoformat()),
                html.escape(
                    f"{r.summary.mdd.recovery_days}d"
                    if r.summary.mdd.recovery_days is not None
                    else "Open"
                ),
                html.escape(fmt_pct(r.summary.avg_drawdown)),
                html.escape(f"{r.summary.longest_drawdown_days}d"),
            )
            for r in comparison.results
        ],
        strategy_indices=range(len(comparison.results)),
    )
    return chart_html + summary_html, trade_indices


def _build_yearly_chart_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> str:
    years = sorted({y for r in comparison.results for y in r.summary.yearly})
    if not years:
        return ""

    fig = go.Figure()
    for idx, res in enumerate(comparison.results):
        color = colors[res.name]
        fig.add_trace(
            go.Bar(
                x=years,
                y=[res.summary.yearly.get(y, 0.0) * 100.0 for y in years],
                name=res.name,
                meta={"s": idx, "t": 0},
                showlegend=False,
                marker={"color": color},
                hovertemplate="%{y:+.2f}%<extra>" + html.escape(res.name) + "</extra>",
            )
        )

    if len(comparison.results) == 1:
        vals = list(comparison.results[0].summary.yearly.values())
        if vals:
            mean_pct = (sum(vals) / len(vals)) * 100.0
            fig.add_hline(
                y=mean_pct,
                line_width=1.2,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"Mean {mean_pct:+.1f}%",
                annotation_position="top right",
                annotation_font={"size": 10, "color": "#dc2626"},
            )

    layout = _base_layout("Calendar-Year TWRR (%)", height=260)
    layout["barmode"] = "group"
    layout["yaxis"]["ticksuffix"] = "%"
    layout["yaxis"]["zerolinecolor"] = "#94a3b8"
    fig.update_layout(**layout)
    chart_html = str(
        fig.to_html(
            include_plotlyjs=False,
            full_html=False,
            div_id="doyaji-yearly-chart",
            config=_PLOT_CONFIG,
        )
    )
    summary_rows: list[tuple[str, ...]] = []
    for res in comparison.results:
        vals = list(res.summary.yearly.values())
        avg_y = (sum(vals) / len(vals)) if vals else None
        summary_rows.append(
            (
                _strategy_cell(res.name, colors[res.name]),
                html.escape(_fmt_rate(res.summary.yearly_win_rate)),
                html.escape(fmt_pct(res.summary.best_year)),
                html.escape(fmt_pct(res.summary.worst_year)),
                html.escape(fmt_pct(avg_y)),
            )
        )
    summary_html = _chart_summary_table(
        ("Strategy", "Win Years", "Best Year", "Worst Year", "Avg Yearly"),
        summary_rows,
        strategy_indices=range(len(comparison.results)),
    )
    return chart_html + summary_html


def _build_rolling_cagr_chart_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> str:
    years = _pick_rolling_chart_years(comparison)
    if years is None:
        return ""

    fig = go.Figure()
    summary_rows: list[tuple[str, ...]] = []
    summary_indices: list[int] = []
    for idx, res in enumerate(comparison.results):
        xs, ys = _rolling_cagr_series(res, years)
        if not xs:
            continue
        color = colors[res.name]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=res.name,
                meta={"s": idx, "t": 0},
                showlegend=False,
                line={"color": color, "width": 1.7},
                hovertemplate="%{y:+.2f}%<extra>" + html.escape(res.name) + "</extra>",
            )
        )
        arr = np.asarray(ys, dtype=np.float64) / 100.0
        summary_indices.append(idx)
        summary_rows.append(
            (
                _strategy_cell(res.name, color),
                html.escape(fmt_pct(float(np.min(arr)))),
                html.escape(fmt_pct(float(np.percentile(arr, 10)))),
                html.escape(fmt_pct(float(np.median(arr)))),
                html.escape(fmt_pct(float(np.max(arr)))),
                html.escape(_fmt_rate(float(np.mean(arr < 0.0)))),
            )
        )

    if not summary_rows:
        return ""

    fig.add_hline(y=0.0, line_width=1, line_dash="dot", line_color="#94a3b8")
    layout = _base_layout(f"Rolling {years}-Year CAGR (%)", height=250)
    layout["yaxis"]["ticksuffix"] = "%"
    layout["yaxis"]["zerolinecolor"] = "#94a3b8"
    fig.update_layout(**layout)
    chart_html = str(
        fig.to_html(
            include_plotlyjs=False,
            full_html=False,
            div_id="doyaji-rolling-chart",
            config=_PLOT_CONFIG,
        )
    )
    summary_html = _chart_summary_table(
        ("Strategy", "Min CAGR", "P10 CAGR", "Median CAGR", "Max CAGR", "Loss Prob"),
        summary_rows,
        strategy_indices=summary_indices,
    )
    return chart_html + summary_html


def _pick_rolling_chart_years(comparison: Comparison) -> int | None:
    configured = sorted({rs.years for r in comparison.results for rs in r.summary.rolling.values()})
    if 3 in configured:
        return 3
    if configured:
        return configured[0]
    if comparison.days >= 365 * 3 + 180:
        return 3
    if comparison.days >= 365 + 180:
        return 1
    return None


def _rolling_cagr_series(res: Result, years: int) -> tuple[list[str], list[float]]:
    if len(res.series) < 2:
        return [], []
    dates = [p.date for p in res.series]
    navs = [p.nav for p in res.series]
    xs: list[str] = []
    ys: list[float] = []
    n = len(dates)

    for i in range(n):
        target = _shift_years(dates[i], years)
        j = bisect_left(dates, target, lo=i + 1)
        if j >= n:
            break
        days = (dates[j] - dates[i]).days
        if days > 0 and navs[i] > 0.0 and navs[j] > 0.0:
            cagr = (navs[j] / navs[i]) ** (365.0 / days) - 1.0
            xs.append(dates[j].isoformat())
            ys.append(cagr * 100.0)
    return xs, ys


def _shift_years(day: datetime.date, years: int) -> datetime.date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def _build_monthly_dist_chart_html(
    comparison: Comparison,
    colors: dict[str, str],
    go: Any,
) -> str:
    has_data = any(bool(r.summary.monthly) for r in comparison.results)
    if not has_data:
        return ""

    fig = go.Figure()
    for idx, res in enumerate(comparison.results):
        vals = [v * 100.0 for v in res.summary.monthly.values()]
        if not vals:
            continue
        color = colors[res.name]
        fig.add_trace(
            go.Histogram(
                x=vals,
                name=res.name,
                meta={"s": idx, "t": 0},
                showlegend=False,
                nbinsx=24,
                opacity=0.65 if len(comparison.results) > 1 else 0.85,
                marker={"color": color, "line": {"color": "#ffffff", "width": 0.6}},
                hovertemplate="%{x:+.1f}%: %{y} mo<extra>" + html.escape(res.name) + "</extra>",
            )
        )

    fig.add_vline(x=0.0, line_width=1, line_dash="dot", line_color="#94a3b8")
    layout = _base_layout("Distribution of Monthly Returns (%)", height=230)
    layout["barmode"] = "overlay"
    layout["xaxis"]["ticksuffix"] = "%"
    layout["yaxis"]["title"] = {"text": "Months", "font": {"size": 10.5, "color": "#6b7280"}}
    fig.update_layout(**layout)
    chart_html = str(
        fig.to_html(
            include_plotlyjs=False,
            full_html=False,
            div_id="doyaji-monthly-dist-chart",
            config=_PLOT_CONFIG,
        )
    )
    summary_rows: list[tuple[str, ...]] = []
    for res in comparison.results:
        vals = list(res.summary.monthly.values())
        avg_m = (sum(vals) / len(vals)) if vals else None
        summary_rows.append(
            (
                _strategy_cell(res.name, colors[res.name]),
                html.escape(_fmt_rate(res.summary.monthly_win_rate)),
                html.escape(fmt_pct(res.summary.best_month)),
                html.escape(fmt_pct(res.summary.worst_month)),
                html.escape(fmt_pct(avg_m)),
                html.escape(fmt_num(res.summary.skew)),
                html.escape(fmt_num(res.summary.kurtosis)),
            )
        )
    summary_html = _chart_summary_table(
        ("Strategy", "Win Months", "Best Month", "Worst Month", "Avg Monthly", "Skew", "Kurtosis"),
        summary_rows,
        strategy_indices=range(len(comparison.results)),
    )
    return chart_html + summary_html


def _build_monthly_heatmaps(comparison: Comparison, go: Any) -> list[tuple[int, str]]:
    blocks: list[tuple[int, str]] = []
    for idx, res in enumerate(comparison.results):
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
                textfont={"size": 9.5},
                zmid=0.0,
                xgap=1,
                ygap=1,
                colorscale=[[0.0, "#dc2626"], [0.5, "#f8fafc"], [1.0, "#16a34a"]],
                colorbar={"title": "%", "len": 0.82, "thickness": 12},
                hovertemplate="%{y}-%{x}: %{z:+.2f}%<extra></extra>",
            )
        )
        layout = _base_layout(
            f"Monthly Returns (%) - {res.name}",
            height=max(230, 24 * len(years) + 96),
            bottom=28,
        )
        layout["yaxis"]["autorange"] = "reversed"
        layout["yaxis"]["type"] = "category"
        layout["yaxis"]["showgrid"] = False
        layout["xaxis"]["showgrid"] = False
        fig.update_layout(**layout)
        chart_html = str(fig.to_html(include_plotlyjs=False, full_html=False, config=_PLOT_CONFIG))
        blocks.append((idx, chart_html + _monthly_avg_summary_table(res)))
    return blocks


def _monthly_avg_summary_table(res: Result) -> str:
    avgs: list[str] = ["Avg"]
    for month in range(1, 13):
        suffix = f"-{month:02d}"
        vals = [v for k, v in res.summary.monthly.items() if k.endswith(suffix)]
        avg_val = (sum(vals) / len(vals)) if vals else None
        avgs.append(html.escape(f"{avg_val * 100:+.1f}%" if avg_val is not None else "-"))
    return _chart_summary_table(("Month", *_MONTH_LABELS), [tuple(avgs)])


def _build_correlation_heatmap(comparison: Comparison, go: Any) -> str:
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
            textfont={"size": 10},
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            xgap=1,
            ygap=1,
            colorscale=[[0.0, "#2b6cb0"], [0.5, "#f8fafc"], [1.0, "#dc2626"]],
            colorbar={"title": "r", "thickness": 12},
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        )
    )
    bar_freq = _comparison_bar_frequency(comparison)
    corr_title = (
        f"Asset {_bar_freq_adjective(bar_freq)} Return Correlation Matrix"
        if bar_freq in {"daily", "weekly", "monthly"}
        else "Asset Return Correlation Matrix"
    )
    layout = _base_layout(
        corr_title,
        height=max(290, 38 * len(tickers) + 100),
        bottom=40,
    )
    layout["margin"]["l"] = 64
    layout["yaxis"]["autorange"] = "reversed"
    layout["yaxis"]["showgrid"] = False
    layout["xaxis"]["showgrid"] = False
    fig.update_layout(**layout)
    chart_html = str(fig.to_html(include_plotlyjs=False, full_html=False, config=_PLOT_CONFIG))
    pairs = [
        (corr[tickers[i]][tickers[j]], f"{tickers[i]} / {tickers[j]}")
        for i in range(len(tickers))
        for j in range(i + 1, len(tickers))
    ]
    if not pairs:
        return chart_html
    lowest_val, lowest_pair = min(pairs, key=lambda p: p[0])
    highest_val, highest_pair = max(pairs, key=lambda p: p[0])
    avg_corr = sum(p[0] for p in pairs) / len(pairs)
    summary_html = _chart_summary_table(
        ("Lowest Pair", "Highest Pair", "Average Pairwise r"),
        [
            (
                html.escape(f"{lowest_pair} ({lowest_val:.2f})"),
                html.escape(f"{highest_pair} ({highest_val:.2f})"),
                html.escape(f"{avg_corr:.2f}"),
            )
        ],
    )
    return chart_html + summary_html


def _build_sidebar_metrics_table(comparison: Comparison, colors: dict[str, str]) -> str:
    results = comparison.results
    has_bench = any(r.summary.beta is not None for r in results)
    has_exec = any(r.execution is not None for r in results)
    bar_freq = _comparison_bar_frequency(comparison)
    freq_adj = _bar_freq_adjective(bar_freq)
    period_rows = _period_win_best_rows(results, bar_freq)

    groups: list[list[tuple[str, list[str]]]] = [
        [
            ("Initial Capital", [f"{r.initial_capital:,.0f}" for r in results]),
            ("Net Contributed", [f"{r.net_contributed:,.0f}" for r in results]),
            ("Final Equity", [f"{r.final_equity:,.0f}" for r in results]),
        ],
        [
            ("Total Return", [fmt_pct(r.summary.total_return) for r in results]),
            ("CAGR", [fmt_pct(r.summary.cagr) for r in results]),
            ("TWRR", [fmt_pct(r.summary.twrr) for r in results]),
            ("XIRR", [fmt_pct(r.summary.xirr) for r in results]),
            ("Modified Dietz", [fmt_pct(r.summary.dietz) for r in results]),
        ],
        [
            ("Sharpe", [f"{r.summary.sharpe:.2f}" for r in results]),
            ("Sortino", [f"{r.summary.sortino:.2f}" for r in results]),
            ("Calmar", [fmt_num(r.summary.calmar) for r in results]),
        ],
        [
            ("Max Drawdown", [fmt_pct(r.summary.mdd.depth) for r in results]),
            (
                "MDD Recovery",
                [
                    f"{r.summary.mdd.recovery_days}d"
                    if r.summary.mdd.recovery_days is not None
                    else "Open"
                    for r in results
                ],
            ),
            ("Avg Drawdown", [fmt_pct(r.summary.avg_drawdown) for r in results]),
            ("Avg DD Days", [f"{r.summary.avg_drawdown_days:.0f}d" for r in results]),
            ("Longest DD Days", [f"{r.summary.longest_drawdown_days}d" for r in results]),
            ("Volatility (ann.)", [_fmt_rate(r.summary.volatility) for r in results]),
        ],
        [
            (f"{freq_adj} VaR (95%)", [fmt_pct(r.summary.var_95) for r in results]),
            (f"{freq_adj} CVaR (95%)", [fmt_pct(r.summary.cvar_95) for r in results]),
            ("Profit Factor", [fmt_num(r.summary.profit_factor) for r in results]),
            ("Payoff Ratio", [fmt_num(r.summary.payoff_ratio) for r in results]),
            ("Skew", [fmt_num(r.summary.skew) for r in results]),
            ("Kurtosis", [fmt_num(r.summary.kurtosis) for r in results]),
        ],
        period_rows,
    ]

    if has_bench:
        groups.append(
            [
                ("Beta", [fmt_num(r.summary.beta) for r in results]),
                ("Correlation", [fmt_num(r.summary.correlation) for r in results]),
                ("Alpha (ann.)", [fmt_pct(r.summary.alpha) for r in results]),
                ("Tracking Error", [_fmt_rate(r.summary.tracking_error) for r in results]),
                ("Info Ratio", [fmt_num(r.summary.information_ratio) for r in results]),
                ("Upside Capture", [_fmt_capture(r.summary.upside_capture) for r in results]),
                ("Downside Capture", [_fmt_capture(r.summary.downside_capture) for r in results]),
            ]
        )

    if has_exec:
        groups.append(
            [
                ("Rebalance", [_fmt_rebalance(r) for r in results]),
                ("Trades", [str(r.execution.trade_count) if r.execution else "-" for r in results]),
                (
                    "Total Fees",
                    [f"{r.execution.total_fees:,.2f}" if r.execution else "-" for r in results],
                ),
                (
                    "Turnover / yr",
                    [
                        _fmt_rate(r.execution.annual_turnover) if r.execution else "-"
                        for r in results
                    ],
                ),
            ]
        )

    header_cells = ["<th>Metric</th>"]
    for res in results:
        dot = _swatch_html(colors[res.name])
        header_cells.append(f"<th>{dot} {html.escape(res.name)}</th>")

    colspan = len(results) + 1
    body_rows: list[str] = []
    for idx, group in enumerate(groups):
        if idx > 0:
            body_rows.append(f'<tr class="sep"><td colspan="{colspan}"></td></tr>')
        for label, values in group:
            cells = "".join(f"<td>{html.escape(v)}</td>" for v in values)
            body_rows.append(f"<tr><td>{html.escape(label)}</td>{cells}</tr>")

    return (
        "<div><h2>Key Performance Metrics</h2>"
        '<div class="tbl-wrap"><table>'
        f"<thead><tr>{''.join(header_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div></div>"
    )


def _build_eoy_table(comparison: Comparison, colors: dict[str, str]) -> str:
    years = sorted({y for r in comparison.results for y in r.summary.yearly})
    if not years:
        return ""

    header_cells = ["<th>Year</th>"]
    for res in comparison.results:
        header_cells.append(f"<th>{_swatch_html(colors[res.name])} {html.escape(res.name)}</th>")

    rows: list[str] = []
    for year in years:
        vals = "".join(
            f"<td>{html.escape(fmt_pct(r.summary.yearly.get(year)))}</td>"
            for r in comparison.results
        )
        rows.append(f"<tr><td>{html.escape(year)}</td>{vals}</tr>")

    return (
        "<div><h2>EOY Returns</h2>"
        '<div class="tbl-wrap"><table>'
        f"<thead><tr>{''.join(header_cells)}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div></div>"
    )


def _build_weights_block(comparison: Comparison, colors: dict[str, str]) -> str:
    items: list[str] = []
    for res in comparison.results:
        ex = res.execution
        if ex is None:
            continue
        weights_txt = (
            ", ".join(f"{k} {v * 100:.1f}%" for k, v in ex.target_weights.items())
            if ex.target_weights
            else "Custom strategy"
        )
        shares = "Fractional" if ex.fractional else "Integer"
        fees = f"{ex.fee_bps:g}/{ex.slippage_bps:g} bps"
        extras = [shares, fees, _fmt_execution(ex.execution)]
        if ex.warmup_days > 0:
            extras.append(f"Warmup {ex.warmup_days}d")
        if ex.cash_yield:
            extras.append(f"Cash {ex.cash_yield}")
        items.append(
            f'<li><span class="kv-name">{_swatch_html(colors[res.name])}'
            f"{html.escape(res.name)}</span><br>"
            f"{html.escape(weights_txt)} | {html.escape(' | '.join(extras))}</li>"
        )
    if not items:
        return ""
    return (
        f'<div><h2>Strategy Configuration</h2><ul class="weights-list">{"".join(items)}</ul></div>'
    )


def _build_performance_table(comparison: Comparison, colors: dict[str, str]) -> str:
    headers = (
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
    )
    rows = [
        (
            _strategy_cell(r.name, colors[r.name]),
            html.escape(f"{r.initial_capital:,.0f}"),
            html.escape(f"{r.net_contributed:,.0f}"),
            html.escape(f"{r.final_equity:,.0f}"),
            html.escape(fmt_pct(r.summary.total_return)),
            html.escape(fmt_pct(r.summary.cagr)),
            html.escape(fmt_pct(r.summary.twrr)),
            html.escape(fmt_pct(r.summary.xirr)),
            html.escape(fmt_pct(r.summary.dietz)),
            html.escape(f"{r.summary.sharpe:.2f}"),
            html.escape(f"{r.summary.sortino:.2f}"),
            html.escape(fmt_num(r.summary.calmar)),
        )
        for r in comparison.results
    ]
    return _raw_html_table("Performance Summary", headers, rows)


def _build_risk_benchmark_table(comparison: Comparison, colors: dict[str, str]) -> str:
    has_bench = any(r.summary.beta is not None for r in comparison.results)
    base_headers = (
        "Strategy",
        "MDD",
        "MDD Recov",
        "Avg DD",
        "Vol",
        "VaR 95%",
        "CVaR 95%",
        "In Mkt",
        "Win (M)",
        "PF",
        "Best Y",
        "Worst Y",
    )
    headers = (
        (*base_headers, "Beta", "Corr", "Alpha", "Up Cap", "Down Cap", "Track Err", "Info Ratio")
        if has_bench
        else base_headers
    )

    rows: list[tuple[str, ...]] = []
    for r in comparison.results:
        s = r.summary
        recov = f"{s.mdd.recovery_days}d" if s.mdd.recovery_days is not None else "Open"
        base = (
            _strategy_cell(r.name, colors[r.name]),
            html.escape(fmt_pct(s.mdd.depth)),
            html.escape(recov),
            html.escape(fmt_pct(s.avg_drawdown)),
            html.escape(_fmt_rate(s.volatility)),
            html.escape(fmt_pct(s.var_95)),
            html.escape(fmt_pct(s.cvar_95)),
            html.escape(_fmt_rate(s.time_in_market)),
            html.escape(_fmt_rate(s.monthly_win_rate)),
            html.escape(fmt_num(s.profit_factor)),
            html.escape(fmt_pct(s.best_year)),
            html.escape(fmt_pct(s.worst_year)),
        )
        if has_bench:
            rows.append(
                (
                    *base,
                    html.escape(fmt_num(s.beta)),
                    html.escape(fmt_num(s.correlation)),
                    html.escape(fmt_pct(s.alpha)),
                    html.escape(_fmt_capture(s.upside_capture)),
                    html.escape(_fmt_capture(s.downside_capture)),
                    html.escape(_fmt_rate(s.tracking_error)),
                    html.escape(fmt_num(s.information_ratio)),
                )
            )
        else:
            rows.append(base)
    return _raw_html_table("Risk, Tail & Benchmark Metrics", headers, rows)


def _build_execution_table(comparison: Comparison, colors: dict[str, str]) -> str:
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
        rows.append(
            (
                _strategy_cell(r.name, colors[r.name]),
                html.escape(weights_txt),
                html.escape(_fmt_rebalance(r)),
                html.escape(_fmt_execution(ex.execution)),
                html.escape("Fractional" if ex.fractional else "Integer"),
                html.escape(f"{ex.fee_bps:g} / {ex.slippage_bps:g} bps"),
                html.escape(ex.cash_yield or "0%"),
                html.escape(str(ex.trade_count)),
                html.escape(f"{ex.total_fees:,.2f}"),
                html.escape(_fmt_rate(ex.annual_turnover)),
            )
        )
    if not rows:
        return ""
    return _raw_html_table(
        "Strategy Configuration & Execution",
        (
            "Strategy",
            "Weights",
            "Rebalance",
            "Fill",
            "Shares",
            "Fee / Slip",
            "Cash Yield",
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
        ("Strategy", "Win", "N", "Min", "P10", "Med", "Loss%"),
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
                    dd.recovery.isoformat() if dd.recovery else "Open",
                    f"{dd.recovery_days}d" if dd.recovery_days is not None else "-",
                )
            )
    if not rows:
        return ""
    return _html_table(
        "Worst Drawdowns (Top 5)",
        ("Strategy", "#", "Depth", "Peak", "Recovery", "Days"),
        rows,
    )


def _base_layout(title: str, *, height: int, bottom: int = 38) -> dict[str, Any]:
    return {
        "title": {
            "text": f"<b>{title}</b>",
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 13, "color": "#111827"},
        },
        "height": height,
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": "#ffffff",
            "bordercolor": "#d1d5db",
            "font": {"size": 11, "color": "#111827"},
        },
        "font": {
            "family": "system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif",
            "size": 11,
            "color": "#4b5563",
        },
        "margin": {"l": 52, "r": 16, "t": 36, "b": bottom},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(255,255,255,0.85)",
            "font": {"size": 11, "color": "#374151"},
        },
        "xaxis": {
            "showgrid": True,
            "gridcolor": "#eef1f5",
            "gridwidth": 1,
            "showline": False,
            "zeroline": False,
            "tickfont": {"size": 10.5, "color": "#6b7280"},
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": "#eef1f5",
            "gridwidth": 1,
            "showline": False,
            "zeroline": True,
            "zerolinecolor": "#cbd5e1",
            "zerolinewidth": 1,
            "tickfont": {"size": 10.5, "color": "#6b7280"},
        },
    }


def _color_for(index: int) -> str:
    return _PALETTE[index % len(_PALETTE)]


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    stripped = hex_color.lstrip("#")
    r, g, b = int(stripped[0:2], 16), int(stripped[2:4], 16), int(stripped[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


def _swatch_html(color: str) -> str:
    return f'<span class="swatch" style="background:{color}"></span>'


def _strategy_cell(name: str, color: str) -> str:
    return f'<span class="kv-name">{_swatch_html(color)}{html.escape(name)}</span>'


def _format_strategy_badges(comparison: Comparison, colors: dict[str, str]) -> str:
    items = [
        f'<span class="badge">{_swatch_html(colors[r.name])}{html.escape(r.name)}</span>'
        for r in comparison.results
    ]
    return f'<div class="badges">{"".join(items)}</div>'


def _comparison_bar_frequency(comparison: Comparison) -> str:
    return comparison.results[0].summary.bar_frequency if comparison.results else "daily"


def _bar_freq_adjective(bar_freq: str) -> str:
    labels = {
        "daily": "Daily",
        "weekly": "Weekly",
        "monthly": "Monthly",
        "quarterly": "Quarterly",
        "yearly": "Yearly",
    }
    return labels.get(bar_freq, "Bar")


def _period_win_best_rows(
    results: Sequence[Result],
    bar_freq: str,
) -> list[tuple[str, list[str]]]:
    rows: list[tuple[str, list[str]]] = [
        ("Time in Market", [_fmt_rate(r.summary.time_in_market) for r in results]),
    ]
    if bar_freq == "daily":
        rows.extend(
            [
                ("Win Days", [_fmt_rate(r.summary.daily_win_rate) for r in results]),
                ("Win Months", [_fmt_rate(r.summary.monthly_win_rate) for r in results]),
                ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
                ("Best Day", [fmt_pct(r.summary.best_day) for r in results]),
                ("Worst Day", [fmt_pct(r.summary.worst_day) for r in results]),
                ("Best Month", [fmt_pct(r.summary.best_month) for r in results]),
                ("Worst Month", [fmt_pct(r.summary.worst_month) for r in results]),
                ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
                ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
            ]
        )
        return rows
    if bar_freq == "monthly":
        rows.extend(
            [
                ("Win Months", [_fmt_rate(r.summary.monthly_win_rate) for r in results]),
                ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
                ("Best Month", [fmt_pct(r.summary.best_month) for r in results]),
                ("Worst Month", [fmt_pct(r.summary.worst_month) for r in results]),
                ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
                ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
            ]
        )
        return rows
    if bar_freq == "yearly":
        rows.extend(
            [
                ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
                ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
                ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
            ]
        )
        return rows

    bar_plural = "Weeks" if bar_freq == "weekly" else "Bars"
    bar_singular = "Week" if bar_freq == "weekly" else "Bar"
    rows.extend(
        [
            (f"Win {bar_plural}", [_fmt_rate(r.summary.daily_win_rate) for r in results]),
            ("Win Months", [_fmt_rate(r.summary.monthly_win_rate) for r in results]),
            ("Win Years", [_fmt_rate(r.summary.yearly_win_rate) for r in results]),
            (f"Best {bar_singular}", [fmt_pct(r.summary.best_day) for r in results]),
            (f"Worst {bar_singular}", [fmt_pct(r.summary.worst_day) for r in results]),
            ("Best Month", [fmt_pct(r.summary.best_month) for r in results]),
            ("Worst Month", [fmt_pct(r.summary.worst_month) for r in results]),
            ("Best Year", [fmt_pct(r.summary.best_year) for r in results]),
            ("Worst Year", [fmt_pct(r.summary.worst_year) for r in results]),
        ]
    )
    return rows


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def _fmt_capture(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%"


def _fmt_execution(mode: str) -> str:
    return "Next Close" if mode == "next_close" else "Close"


def _fmt_rebalance(result: Result) -> str:
    ex = result.execution
    if ex is None:
        return "-"
    label = ex.rebalance or "custom"
    if ex.drift_band is not None:
        label += f" ({ex.drift_band * 100:.0f}% band)"
    return label


def _wrap_chart(chart_html: str, *, strategy_idx: int | None = None) -> str:
    if not chart_html:
        return ""
    attr = f' data-strategy-idx="{strategy_idx}"' if strategy_idx is not None else ""
    return f'<div class="chart-card"{attr}>{chart_html}</div>'


def _chart_summary_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    strategy_indices: Sequence[int] | None = None,
) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr_parts: list[str] = []
    for row_idx, row in enumerate(rows):
        cells = "".join(f"<td>{c}</td>" for c in row)
        if strategy_indices is not None and row_idx < len(strategy_indices):
            s_idx = strategy_indices[row_idx]
            tr_parts.append(
                f'<tr class="strat-row" data-strategy-row="{s_idx}" role="button" tabindex="0" '
                f'aria-pressed="true" title="Click to show or hide strategy on charts" '
                f'onclick="doyajiToggleStrategy({s_idx})" '
                f"onkeydown=\"if(event.key==='Enter'||event.key===' ')"
                f'{{event.preventDefault();doyajiToggleStrategy({s_idx});}}">{cells}</tr>'
            )
        else:
            tr_parts.append(f"<tr>{cells}</tr>")
    return (
        '<div class="chart-summary"><div class="tbl-wrap">'
        f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(tr_parts)}</tbody></table>"
        "</div></div>"
    )


def _html_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    escaped_rows = [[html.escape(c) for c in row] for row in rows]
    return _raw_html_table(title, headers, escaped_rows)


def _raw_html_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (
        f"<div><h2>{html.escape(title)}</h2>"
        f'<div class="tbl-wrap"><table><thead><tr>{th}</tr></thead>'
        f"<tbody>{tr}</tbody></table></div></div>"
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
