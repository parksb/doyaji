from __future__ import annotations

import datetime
import math
from bisect import bisect_left
from collections.abc import Sequence

import numpy as np
import pyxirr
from numpy.typing import NDArray

from doyaji.models import (
    Cashflow,
    DoyajiError,
    Drawdown,
    Frequency,
    PriceFrame,
    RollingStats,
    Summary,
)

_FREQUENCY_PERIODS: dict[str, float] = {
    "daily": 252.0,
    "weekly": 52.0,
    "monthly": 12.0,
    "quarterly": 4.0,
    "yearly": 1.0,
}


def infer_bar_frequency(dates: Sequence[datetime.date]) -> tuple[str, float]:
    """Infer bar frequency label and annualization factor from observation dates."""
    if len(dates) < 2:
        return "daily", 252.0

    gaps = np.array(
        [(dates[i] - dates[i - 1]).days for i in range(1, len(dates))],
        dtype=np.float64,
    )
    median_gap = float(np.median(gaps))
    if median_gap <= 4.0:
        return "daily", 252.0
    if 5.0 <= median_gap <= 10.0:
        return "weekly", 52.0
    if 20.0 <= median_gap <= 40.0:
        return "monthly", 12.0
    if 75.0 <= median_gap <= 105.0:
        return "quarterly", 4.0
    if 330.0 <= median_gap <= 400.0:
        return "yearly", 1.0

    total_years = (dates[-1] - dates[0]).days / 365.25
    ppy = (len(dates) - 1) / total_years if total_years > 0 else 252.0
    return "custom", float(ppy)


def resolve_frequency(
    dates: Sequence[datetime.date],
    frequency: Frequency | str = Frequency.AUTO,
) -> tuple[str, float]:
    """Resolve an explicit or automatic bar frequency into (label, periods_per_year)."""
    try:
        freq = Frequency(frequency)
    except ValueError as err:
        raise DoyajiError(
            "INVALID_FREQUENCY",
            f"Invalid frequency '{frequency}'.",
            hint="Supported values: auto, daily, weekly, monthly, quarterly, yearly.",
        ) from err
    if freq is Frequency.AUTO:
        return infer_bar_frequency(dates)
    return freq.value, _FREQUENCY_PERIODS[freq.value]


def compute_nav(
    dates: Sequence[datetime.date],
    equity: NDArray[np.float64],
    cashflows: Sequence[Cashflow],
) -> NDArray[np.float64]:
    """Compute cashflow-adjusted daily NAV starting at 1000.0."""
    n = len(dates)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    flow_by_date = _aggregate_cashflows(cashflows)
    nav = np.empty(n, dtype=np.float64)
    nav[0] = 1000.0

    for i in range(1, n):
        prev_eq = equity[i - 1]
        if prev_eq > 0:
            daily_cf = flow_by_date.get(dates[i], 0.0)
            daily_ret = (equity[i] - daily_cf) / prev_eq - 1.0
            nav[i] = nav[i - 1] * (1.0 + daily_ret)
        else:
            nav[i] = nav[i - 1]

    return nav


def compute_drawdown_series(nav: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute daily underwater drawdown percentages from a NAV series."""
    if len(nav) == 0:
        return np.empty(0, dtype=np.float64)
    peaks = np.maximum.accumulate(nav)
    return np.where(peaks > 0, nav / peaks - 1.0, 0.0)


def asset_correlations(
    frame: PriceFrame,
    tickers: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute pairwise daily return correlations across the specified tickers."""
    valid = [t for t in tickers if t in frame.tickers]
    if len(valid) < 2 or len(frame) < 3:
        return {}

    returns = np.column_stack([_period_returns(frame.series(t)) for t in valid])
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_matrix = np.corrcoef(returns, rowvar=False)
    result: dict[str, dict[str, float]] = {}

    for i, row_ticker in enumerate(valid):
        row_map: dict[str, float] = {}
        for j, col_ticker in enumerate(valid):
            val = float(corr_matrix[i, j])
            row_map[col_ticker] = 0.0 if not math.isfinite(val) else round(val, 4)
        result[row_ticker] = row_map
    return result


def summarize(
    dates: Sequence[datetime.date],
    equity: NDArray[np.float64],
    initial_capital: float,
    cashflows: Sequence[Cashflow],
    *,
    nav: NDArray[np.float64] | None = None,
    benchmark_prices: NDArray[np.float64] | None = None,
    risk_free_rate: float = 0.0,
    risk_free_series: NDArray[np.float64] | None = None,
    rolling_years: Sequence[int] = (),
    time_in_market: float | None = None,
    frequency: Frequency | str = Frequency.AUTO,
    periods_per_year: float | None = None,
) -> Summary:
    """Compute full return, risk, drawdown, tail, monthly, benchmark, and rolling metrics."""
    active_nav = compute_nav(dates, equity, cashflows) if nav is None else nav
    total_days = (dates[-1] - dates[0]).days
    bar_freq, inferred_ppy = resolve_frequency(dates, frequency)
    ppy = float(periods_per_year) if periods_per_year is not None else inferred_ppy
    if ppy <= 0.0:
        raise DoyajiError(
            "INVALID_FREQUENCY",
            f"periods_per_year must be positive (got {ppy}).",
        )

    twrr = float(active_nav[-1] / active_nav[0] - 1.0) if active_nav[0] > 0 else 0.0
    total_return = _total_return(initial_capital, equity[-1], cashflows)
    cagr = _annualize(active_nav[-1] / active_nav[0], total_days) if active_nav[0] > 0 else 0.0
    xirr = _compute_xirr(dates[0], dates[-1], initial_capital, float(equity[-1]), cashflows)
    dietz = _modified_dietz(dates[0], dates[-1], initial_capital, float(equity[-1]), cashflows)

    episodes = _drawdown_episodes(dates, active_nav)
    top_dds = sorted(episodes, key=lambda d: d.depth)[:5]
    mdd = top_dds[0] if top_dds else Drawdown(depth=0.0, peak=dates[0], trough=dates[0])
    avg_dd, avg_dd_days, longest_dd_days = _drawdown_stats(episodes, dates[-1])

    bar_returns = _period_returns(active_nav)
    rf_series = (
        risk_free_series
        if risk_free_series is not None and len(risk_free_series) == len(bar_returns)
        else None
    )
    volatility = _annualized_volatility(bar_returns, periods_per_year=ppy)
    sharpe = _sharpe_ratio(
        bar_returns,
        volatility,
        risk_free_rate,
        periods_per_year=ppy,
        rf_series=rf_series,
    )
    sortino = _sortino_ratio(
        bar_returns,
        risk_free_rate,
        periods_per_year=ppy,
        rf_series=rf_series,
    )
    calmar = (cagr / abs(mdd.depth)) if mdd.depth < 0 else None
    var_95, cvar_95 = _tail_risk(bar_returns)
    profit_factor, payoff_ratio = _gain_loss_ratios(bar_returns)
    skew, kurtosis = _return_moments(bar_returns)

    beta, correlation, alpha, tracking_error, info_ratio = _benchmark_stats(
        bar_returns,
        benchmark_prices,
        risk_free_rate=risk_free_rate,
        periods_per_year=ppy,
        rf_series=rf_series,
    )
    yearly = _yearly_twrr(dates, active_nav)
    monthly = _monthly_twrr(dates, active_nav)
    upside_capture, downside_capture = _capture_ratios(dates, monthly, benchmark_prices)
    rolling = _rolling_stats(dates, active_nav, rolling_years)

    month_vals = list(monthly.values())
    year_vals = list(yearly.values())
    active_bars = bar_returns[bar_returns != 0.0]
    daily_win_rate = float(np.mean(active_bars > 0.0)) if len(active_bars) > 0 else 0.0
    monthly_win_rate = (
        sum(1 for v in month_vals if v > 0.0) / len(month_vals) if month_vals else 0.0
    )
    yearly_win_rate = sum(1 for v in year_vals if v > 0.0) / len(year_vals) if year_vals else 0.0
    exposure = (
        float(time_in_market)
        if time_in_market is not None
        else (float(np.mean(bar_returns != 0.0)) if len(bar_returns) > 0 else 0.0)
    )

    return Summary(
        total_return=total_return,
        cagr=cagr,
        twrr=twrr,
        xirr=xirr,
        dietz=dietz,
        mdd=mdd,
        volatility=volatility,
        sharpe=sharpe,
        sortino=sortino,
        bar_frequency=bar_freq,
        calmar=calmar,
        var_95=var_95,
        cvar_95=cvar_95,
        time_in_market=exposure,
        daily_win_rate=daily_win_rate,
        monthly_win_rate=monthly_win_rate,
        yearly_win_rate=yearly_win_rate,
        best_day=float(np.max(bar_returns)) if len(bar_returns) > 0 else None,
        worst_day=float(np.min(bar_returns)) if len(bar_returns) > 0 else None,
        best_month=max(month_vals) if month_vals else None,
        worst_month=min(month_vals) if month_vals else None,
        best_year=max(year_vals) if year_vals else None,
        worst_year=min(year_vals) if year_vals else None,
        avg_drawdown=avg_dd,
        avg_drawdown_days=avg_dd_days,
        longest_drawdown_days=longest_dd_days,
        profit_factor=profit_factor,
        payoff_ratio=payoff_ratio,
        skew=skew,
        kurtosis=kurtosis,
        beta=beta,
        correlation=correlation,
        alpha=alpha,
        tracking_error=tracking_error,
        information_ratio=info_ratio,
        upside_capture=upside_capture,
        downside_capture=downside_capture,
        top_drawdowns=top_dds,
        yearly=yearly,
        monthly=monthly,
        rolling=rolling,
    )


def _aggregate_cashflows(cashflows: Sequence[Cashflow]) -> dict[datetime.date, float]:
    totals: dict[datetime.date, float] = {}
    for cf in cashflows:
        totals[cf.date] = totals.get(cf.date, 0.0) + cf.amount
    return totals


def _total_return(
    initial_capital: float,
    final_equity: float,
    cashflows: Sequence[Cashflow],
) -> float:
    net_invested = initial_capital + sum(cf.amount for cf in cashflows)
    if net_invested <= 0:
        return 0.0
    return float((final_equity - net_invested) / net_invested)


def _annualize(growth_multiple: float, total_days: int) -> float:
    if total_days <= 0 or growth_multiple <= 0:
        return 0.0
    return float(growth_multiple ** (365.0 / total_days) - 1.0)


def _compute_xirr(
    start: datetime.date,
    end: datetime.date,
    initial_capital: float,
    final_equity: float,
    cashflows: Sequence[Cashflow],
) -> float | None:
    total_days = (end - start).days
    if total_days <= 0 or initial_capital <= 0 or final_equity <= 0:
        return None
    if not cashflows:
        return _annualize(final_equity / initial_capital, total_days)

    cf_dates = [start]
    cf_amounts = [-float(initial_capital)]
    for cf in cashflows:
        cf_dates.append(cf.date)
        cf_amounts.append(-float(cf.amount))
    cf_dates.append(end)
    cf_amounts.append(float(final_equity))

    try:
        value = pyxirr.xirr(cf_dates, cf_amounts)
    except ValueError:
        return None

    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _modified_dietz(
    start: datetime.date,
    end: datetime.date,
    initial_capital: float,
    final_equity: float,
    cashflows: Sequence[Cashflow],
) -> float:
    total_days = (end - start).days
    net_cf = sum(cf.amount for cf in cashflows)
    profit = final_equity - (initial_capital + net_cf)

    if total_days <= 0:
        return profit / initial_capital if initial_capital > 0 else 0.0

    weighted_cf = sum(cf.amount * ((end - cf.date).days / total_days) for cf in cashflows)
    avg_capital = initial_capital + weighted_cf
    if avg_capital <= 0:
        return 0.0
    return float(profit / avg_capital)


def _drawdown_episodes(
    dates: Sequence[datetime.date],
    nav: NDArray[np.float64],
) -> list[Drawdown]:
    n = len(nav)
    if n == 0:
        return []

    episodes: list[Drawdown] = []
    peak_idx = 0
    trough_idx = 0
    in_drawdown = False

    for i in range(1, n):
        if nav[i] >= nav[peak_idx]:
            if in_drawdown and nav[trough_idx] < nav[peak_idx]:
                episodes.append(_build_drawdown(dates, nav, peak_idx, trough_idx, recovery_idx=i))
            peak_idx = i
            trough_idx = i
            in_drawdown = False
        elif nav[i] < nav[trough_idx]:
            trough_idx = i
            in_drawdown = True
        else:
            in_drawdown = True

    if in_drawdown and nav[trough_idx] < nav[peak_idx]:
        episodes.append(_build_drawdown(dates, nav, peak_idx, trough_idx, recovery_idx=None))

    return episodes


def _drawdown_stats(
    episodes: Sequence[Drawdown],
    end_date: datetime.date,
) -> tuple[float, float, int]:
    if not episodes:
        return 0.0, 0.0, 0

    durations = [
        ep.recovery_days if ep.recovery_days is not None else max(0, (end_date - ep.peak).days)
        for ep in episodes
    ]
    avg_depth = sum(ep.depth for ep in episodes) / len(episodes)
    avg_days = sum(durations) / len(durations)
    return float(avg_depth), float(avg_days), int(max(durations))


def _build_drawdown(
    dates: Sequence[datetime.date],
    nav: NDArray[np.float64],
    peak_idx: int,
    trough_idx: int,
    *,
    recovery_idx: int | None,
) -> Drawdown:
    depth = float(nav[trough_idx] / nav[peak_idx] - 1.0) if nav[peak_idx] > 0 else 0.0
    recovery = dates[recovery_idx] if recovery_idx is not None else None
    recovery_days = (recovery - dates[peak_idx]).days if recovery is not None else None
    return Drawdown(
        depth=depth,
        peak=dates[peak_idx],
        trough=dates[trough_idx],
        recovery=recovery,
        recovery_days=recovery_days,
    )


def _period_returns(series: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(series) < 2:
        return np.empty(0, dtype=np.float64)
    prev = series[:-1]
    return np.where(prev > 0, series[1:] / prev - 1.0, 0.0)


def _annualized_volatility(
    returns: NDArray[np.float64],
    *,
    periods_per_year: float = 252.0,
) -> float:
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns, ddof=1) * math.sqrt(periods_per_year))


def _sharpe_ratio(
    returns: NDArray[np.float64],
    volatility: float,
    risk_free_rate: float,
    *,
    periods_per_year: float = 252.0,
    rf_series: NDArray[np.float64] | None = None,
) -> float:
    if len(returns) < 2:
        return 0.0
    if rf_series is not None:
        excess = returns - rf_series
        excess_vol = float(np.std(excess, ddof=1) * math.sqrt(periods_per_year))
        if excess_vol <= 0:
            return 0.0
        return float((np.mean(excess) * periods_per_year) / excess_vol)
    if volatility <= 0:
        return 0.0
    ann_mean = float(np.mean(returns) * periods_per_year)
    return float((ann_mean - risk_free_rate) / volatility)


def _sortino_ratio(
    returns: NDArray[np.float64],
    risk_free_rate: float,
    *,
    periods_per_year: float = 252.0,
    rf_series: NDArray[np.float64] | None = None,
) -> float:
    if len(returns) < 2:
        return 0.0
    period_rf = rf_series if rf_series is not None else risk_free_rate / periods_per_year
    excess = returns - period_rf
    downside = np.minimum(excess, 0.0)
    downside_dev = float(math.sqrt(float(np.mean(downside * downside)) * periods_per_year))
    if downside_dev <= 0:
        return 0.0
    ann_excess = float(np.mean(excess) * periods_per_year)
    return float(ann_excess / downside_dev)


def _tail_risk(returns: NDArray[np.float64]) -> tuple[float, float]:
    if len(returns) < 2:
        return 0.0, 0.0
    var_95 = float(np.percentile(returns, 5))
    tail = returns[returns <= var_95]
    cvar_95 = float(np.mean(tail)) if len(tail) > 0 else var_95
    return var_95, cvar_95


def _gain_loss_ratios(returns: NDArray[np.float64]) -> tuple[float | None, float | None]:
    gains = returns[returns > 0.0]
    losses = returns[returns < 0.0]
    if len(gains) == 0 or len(losses) == 0:
        return None, None
    loss_sum = abs(float(np.sum(losses)))
    loss_mean = abs(float(np.mean(losses)))
    profit_factor = float(np.sum(gains)) / loss_sum if loss_sum > 0 else None
    payoff_ratio = float(np.mean(gains)) / loss_mean if loss_mean > 0 else None
    return profit_factor, payoff_ratio


def _return_moments(returns: NDArray[np.float64]) -> tuple[float | None, float | None]:
    n = len(returns)
    if n < 3:
        return None, None
    std = float(np.std(returns, ddof=1))
    if std <= 0.0:
        return None, None
    z = (returns - float(np.mean(returns))) / std
    skew = float((n / ((n - 1) * (n - 2))) * float(np.sum(z**3)))
    if n < 4:
        return skew, None
    m4 = float(np.sum(z**4))
    kurt = float(
        (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))) * m4
        - 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))
    )
    return skew, kurt


def _benchmark_stats(
    portfolio_returns: NDArray[np.float64],
    benchmark_prices: NDArray[np.float64] | None,
    *,
    risk_free_rate: float,
    periods_per_year: float = 252.0,
    rf_series: NDArray[np.float64] | None = None,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    if benchmark_prices is None or len(portfolio_returns) < 2:
        return None, None, None, None, None

    bench_returns = _period_returns(benchmark_prices)
    if len(bench_returns) != len(portfolio_returns):
        return None, None, None, None, None

    bench_var = float(np.var(bench_returns, ddof=1))
    port_std = float(np.std(portfolio_returns, ddof=1))
    bench_std = math.sqrt(bench_var) if bench_var > 0 else 0.0
    if bench_var <= 0 or port_std <= 0 or bench_std <= 0:
        return None, None, None, None, None

    cov = float(np.cov(portfolio_returns, bench_returns, ddof=1)[0, 1])
    beta = cov / bench_var
    corr = cov / (port_std * bench_std)

    ann_port = float(np.mean(portfolio_returns) * periods_per_year)
    ann_bench = float(np.mean(bench_returns) * periods_per_year)
    ann_rf = (
        float(np.mean(rf_series) * periods_per_year) if rf_series is not None else risk_free_rate
    )
    alpha = (ann_port - ann_rf) - beta * (ann_bench - ann_rf)

    active = portfolio_returns - bench_returns
    te = float(np.std(active, ddof=1) * math.sqrt(periods_per_year))
    info_ratio = float((ann_port - ann_bench) / te) if te > 0 else None

    return float(beta), float(corr), float(alpha), float(te), info_ratio


def _capture_ratios(
    dates: Sequence[datetime.date],
    portfolio_monthly: dict[str, float],
    benchmark_prices: NDArray[np.float64] | None,
) -> tuple[float | None, float | None]:
    if benchmark_prices is None or len(benchmark_prices) != len(dates) or len(dates) < 2:
        return None, None

    bench_monthly = _monthly_twrr(dates, benchmark_prices)
    shared = sorted(set(portfolio_monthly) & set(bench_monthly))
    if not shared:
        return None, None

    up_pairs = [(portfolio_monthly[m], bench_monthly[m]) for m in shared if bench_monthly[m] > 0.0]
    down_pairs = [
        (portfolio_monthly[m], bench_monthly[m]) for m in shared if bench_monthly[m] < 0.0
    ]
    return _geometric_capture(up_pairs), _geometric_capture(down_pairs)


def _geometric_capture(pairs: Sequence[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    port_growth = 1.0
    bench_growth = 1.0
    for p_ret, b_ret in pairs:
        port_growth *= max(1e-9, 1.0 + p_ret)
        bench_growth *= max(1e-9, 1.0 + b_ret)

    exp = 12.0 / len(pairs)
    port_ann = port_growth**exp - 1.0
    bench_ann = bench_growth**exp - 1.0
    if abs(bench_ann) < 1e-12:
        return None
    return float(port_ann / bench_ann)


def _yearly_twrr(
    dates: Sequence[datetime.date],
    nav: NDArray[np.float64],
) -> dict[str, float]:
    if len(dates) == 0:
        return {}

    year_end_idx: dict[int, int] = {}
    for idx, day in enumerate(dates):
        year_end_idx[day.year] = idx

    yearly: dict[str, float] = {}
    prev_nav = float(nav[0])
    for year in sorted(year_end_idx):
        end_nav = float(nav[year_end_idx[year]])
        yearly[str(year)] = (end_nav / prev_nav - 1.0) if prev_nav > 0 else 0.0
        prev_nav = end_nav
    return yearly


def _monthly_twrr(
    dates: Sequence[datetime.date],
    nav: NDArray[np.float64],
) -> dict[str, float]:
    if len(dates) == 0:
        return {}

    month_end_idx: dict[tuple[int, int], int] = {}
    for idx, day in enumerate(dates):
        month_end_idx[(day.year, day.month)] = idx

    monthly: dict[str, float] = {}
    prev_nav = float(nav[0])
    for year, month in sorted(month_end_idx):
        end_nav = float(nav[month_end_idx[(year, month)]])
        monthly[f"{year:04d}-{month:02d}"] = (end_nav / prev_nav - 1.0) if prev_nav > 0 else 0.0
        prev_nav = end_nav
    return monthly


def _rolling_stats(
    dates: Sequence[datetime.date],
    nav: NDArray[np.float64],
    rolling_years: Sequence[int],
) -> dict[str, RollingStats]:
    stats: dict[str, RollingStats] = {}
    date_list = list(dates)

    for years in sorted({y for y in rolling_years if y > 0}):
        cagrs = _rolling_window_cagrs(date_list, nav, years)
        if len(cagrs) == 0:
            continue

        arr = np.asarray(cagrs, dtype=np.float64)
        stats[f"{years}y"] = RollingStats(
            years=years,
            windows=len(cagrs),
            min_cagr=float(np.min(arr)),
            median_cagr=float(np.median(arr)),
            p10_cagr=float(np.percentile(arr, 10)),
            loss_prob=float(np.mean(arr < 0.0)),
        )
    return stats


def _rolling_window_cagrs(
    dates: list[datetime.date],
    nav: NDArray[np.float64],
    years: int,
) -> list[float]:
    cagrs: list[float] = []
    n = len(dates)

    for i in range(n):
        target = _add_years(dates[i], years)
        j = bisect_left(dates, target, lo=i + 1)
        if j >= n:
            break

        days = (dates[j] - dates[i]).days
        if days > 0 and nav[i] > 0 and nav[j] > 0:
            cagrs.append(float((nav[j] / nav[i]) ** (365.0 / days) - 1.0))

    return cagrs


def _add_years(day: datetime.date, years: int) -> datetime.date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)
