from __future__ import annotations

import datetime
import math
from bisect import bisect_left
from collections.abc import Sequence

import numpy as np
import pyxirr
from numpy.typing import NDArray

from doyaji.models import Cashflow, Drawdown, RollingStats, Summary

_TRADING_DAYS_PER_YEAR = 252.0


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


def summarize(
    dates: Sequence[datetime.date],
    equity: NDArray[np.float64],
    initial_capital: float,
    cashflows: Sequence[Cashflow],
    *,
    nav: NDArray[np.float64] | None = None,
    benchmark_prices: NDArray[np.float64] | None = None,
    risk_free_rate: float = 0.0,
    rolling_years: Sequence[int] = (),
) -> Summary:
    """Compute portfolio return, risk, benchmark, calendar-year, and rolling metrics."""
    active_nav = compute_nav(dates, equity, cashflows) if nav is None else nav
    total_days = (dates[-1] - dates[0]).days

    twrr = float(active_nav[-1] / active_nav[0] - 1.0) if active_nav[0] > 0 else 0.0
    total_return = _total_return(initial_capital, equity[-1], cashflows)
    cagr = _annualize(active_nav[-1] / active_nav[0], total_days) if active_nav[0] > 0 else 0.0
    xirr = _compute_xirr(dates[0], dates[-1], initial_capital, float(equity[-1]), cashflows)
    dietz = _modified_dietz(dates[0], dates[-1], initial_capital, float(equity[-1]), cashflows)
    mdd = _max_drawdown(dates, active_nav)

    daily_returns = _daily_returns(active_nav)
    volatility = _annualized_volatility(daily_returns)
    sharpe = _sharpe_ratio(daily_returns, volatility, risk_free_rate)
    sortino = _sortino_ratio(daily_returns, risk_free_rate)
    calmar = (cagr / abs(mdd.depth)) if mdd.depth < 0 else None

    beta, correlation = _benchmark_stats(daily_returns, benchmark_prices)
    yearly = _yearly_twrr(dates, active_nav)
    rolling = _rolling_stats(dates, active_nav, rolling_years)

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
        calmar=calmar,
        beta=beta,
        correlation=correlation,
        yearly=yearly,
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
    if (end - start).days <= 0 or initial_capital <= 0 or final_equity <= 0:
        return None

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


def _max_drawdown(dates: Sequence[datetime.date], nav: NDArray[np.float64]) -> Drawdown:
    dd = compute_drawdown_series(nav)
    trough_idx = int(np.argmin(dd))
    peak_idx = int(np.argmax(nav[: trough_idx + 1]))
    peak_val = float(nav[peak_idx])

    recovery: datetime.date | None = None
    recovery_days: int | None = None
    for idx in range(trough_idx + 1, len(nav)):
        if nav[idx] >= peak_val:
            recovery = dates[idx]
            recovery_days = (recovery - dates[peak_idx]).days
            break

    return Drawdown(
        depth=float(dd[trough_idx]),
        peak=dates[peak_idx],
        trough=dates[trough_idx],
        recovery=recovery,
        recovery_days=recovery_days,
    )


def _daily_returns(series: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(series) < 2:
        return np.empty(0, dtype=np.float64)
    prev = series[:-1]
    return np.where(prev > 0, series[1:] / prev - 1.0, 0.0)


def _annualized_volatility(returns: NDArray[np.float64]) -> float:
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns, ddof=1) * math.sqrt(_TRADING_DAYS_PER_YEAR))


def _sharpe_ratio(
    returns: NDArray[np.float64],
    volatility: float,
    risk_free_rate: float,
) -> float:
    if len(returns) < 2 or volatility <= 0:
        return 0.0
    ann_mean = float(np.mean(returns) * _TRADING_DAYS_PER_YEAR)
    return float((ann_mean - risk_free_rate) / volatility)


def _sortino_ratio(returns: NDArray[np.float64], risk_free_rate: float) -> float:
    if len(returns) < 2:
        return 0.0
    daily_rf = risk_free_rate / _TRADING_DAYS_PER_YEAR
    downside = np.minimum(returns - daily_rf, 0.0)
    downside_dev = float(math.sqrt(float(np.mean(downside * downside)) * _TRADING_DAYS_PER_YEAR))
    if downside_dev <= 0:
        return 0.0
    ann_mean = float(np.mean(returns) * _TRADING_DAYS_PER_YEAR)
    return float((ann_mean - risk_free_rate) / downside_dev)


def _benchmark_stats(
    portfolio_returns: NDArray[np.float64],
    benchmark_prices: NDArray[np.float64] | None,
) -> tuple[float | None, float | None]:
    if benchmark_prices is None or len(portfolio_returns) < 2:
        return None, None

    bench_returns = _daily_returns(benchmark_prices)
    if len(bench_returns) != len(portfolio_returns):
        return None, None

    bench_var = float(np.var(bench_returns, ddof=1))
    port_std = float(np.std(portfolio_returns, ddof=1))
    bench_std = math.sqrt(bench_var) if bench_var > 0 else 0.0
    if bench_var <= 0 or port_std <= 0 or bench_std <= 0:
        return None, None

    cov = float(np.cov(portfolio_returns, bench_returns, ddof=1)[0, 1])
    beta = cov / bench_var
    corr = cov / (port_std * bench_std)
    return float(beta), float(corr)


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
