from datetime import date, timedelta

import numpy as np
import pytest

from doyaji.metrics import compute_nav, summarize
from doyaji.models import Cashflow


def test_metrics_twrr_vs_xirr_vs_dietz_with_midyear_deposit() -> None:
    dates = (date(2024, 1, 1), date(2024, 7, 2), date(2024, 12, 31))
    equity = np.array([100.0, 620.0, 558.0], dtype=np.float64)
    cashflows = (Cashflow(date=date(2024, 7, 2), amount=500.0),)

    summary = summarize(dates, equity, 100.0, cashflows)

    assert summary.twrr == pytest.approx(0.08, abs=1e-6)
    assert summary.dietz == pytest.approx(-42.0 / 350.0, abs=1e-2)
    assert summary.xirr is not None
    assert summary.xirr == pytest.approx(-0.1174, abs=5e-3)


def test_yearly_twrr_chains_to_cumulative_twrr() -> None:
    dates = (
        date(2023, 1, 2),
        date(2023, 12, 29),
        date(2024, 12, 31),
        date(2025, 12, 31),
    )
    equity = np.array([100.0, 110.0, 121.0, 108.9], dtype=np.float64)

    summary = summarize(dates, equity, 100.0, ())

    assert summary.yearly["2023"] == pytest.approx(0.10)
    assert summary.yearly["2024"] == pytest.approx(0.10)
    assert summary.yearly["2025"] == pytest.approx(-0.10)

    chained = 1.0
    for ret in summary.yearly.values():
        chained *= 1.0 + ret
    assert chained - 1.0 == pytest.approx(summary.twrr)


def test_drawdown_recovery_and_rolling_stats() -> None:
    start = date(2020, 1, 1)
    n = 365 * 4 + 10
    dates = tuple(start + timedelta(days=i) for i in range(n))
    equity = np.array([100.0 * (1.10 ** (i / 365.0)) for i in range(n)], dtype=np.float64)
    equity[100:150] *= 0.8

    summary = summarize(dates, equity, 100.0, (), rolling_years=(1, 3))

    assert summary.mdd.depth < -0.18
    assert summary.mdd.recovery is not None
    assert summary.mdd.recovery_days is not None and summary.mdd.recovery_days > 0
    assert "1y" in summary.rolling
    assert "3y" in summary.rolling
    assert summary.rolling["3y"].loss_prob == pytest.approx(0.0)
    assert summary.rolling["3y"].median_cagr == pytest.approx(0.10, abs=1e-2)


def test_benchmark_beta_and_correlation_identity() -> None:
    start = date(2024, 1, 1)
    dates = tuple(start + timedelta(days=i) for i in range(60))
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0005, 0.01, size=59)
    bench = np.concatenate(([100.0], 100.0 * np.cumprod(1.0 + rets)))
    port = np.concatenate(([100.0], 100.0 * np.cumprod(1.0 + 0.5 * rets)))

    summary = summarize(dates, port, 100.0, (), benchmark_prices=bench)

    assert summary.beta == pytest.approx(0.5, abs=1e-6)
    assert summary.correlation == pytest.approx(1.0, abs=1e-6)
    assert summary.alpha is not None
    assert summary.tracking_error is not None and summary.tracking_error > 0
    assert compute_nav(dates, port, ())[-1] == pytest.approx(1000.0 * port[-1] / port[0])


def test_capture_ratios_identity_and_asymmetry() -> None:
    dates = (
        date(2024, 1, 31),
        date(2024, 2, 29),
        date(2024, 3, 29),
        date(2024, 4, 30),
        date(2024, 5, 31),
    )
    bench = np.array([100.0, 110.0, 99.0, 108.9, 98.01], dtype=np.float64)
    port = np.array([100.0, 108.0, 103.68, 111.9744, 107.495424], dtype=np.float64)

    self_summary = summarize(dates, bench, 100.0, (), benchmark_prices=bench)
    assert self_summary.upside_capture == pytest.approx(1.0, abs=1e-6)
    assert self_summary.downside_capture == pytest.approx(1.0, abs=1e-6)

    asym_summary = summarize(dates, port, 100.0, (), benchmark_prices=bench)
    assert asym_summary.upside_capture is not None
    assert asym_summary.downside_capture is not None
    assert asym_summary.upside_capture > asym_summary.downside_capture
    assert asym_summary.upside_capture == pytest.approx(
        (1.08**12 - 1.0) / (1.10**12 - 1.0), abs=1e-4
    )
    assert asym_summary.downside_capture == pytest.approx(
        (0.96**12 - 1.0) / (0.90**12 - 1.0), abs=1e-4
    )


def test_top_drawdowns_tail_risk_and_monthly_chaining() -> None:
    start = date(2023, 1, 2)
    n = 365
    dates = tuple(start + timedelta(days=i) for i in range(n))
    osc = 1.0 + 0.015 * np.sin(np.arange(n, dtype=np.float64) / 3.0)
    nav = np.linspace(1000.0, 1300.0, n, dtype=np.float64) * osc
    nav[30:55] *= 0.88
    nav[140:180] *= 0.78
    nav[260:280] *= 0.94

    summary = summarize(dates, nav, 1000.0, ())

    assert len(summary.top_drawdowns) >= 3
    depths = [d.depth for d in summary.top_drawdowns]
    assert depths == sorted(depths)
    assert summary.top_drawdowns[0] == summary.mdd
    assert summary.var_95 < 0
    assert summary.cvar_95 <= summary.var_95
    assert 0.0 <= summary.monthly_win_rate <= 1.0
    assert summary.best_month is not None and summary.worst_month is not None

    chained = 1.0
    for ret in summary.monthly.values():
        chained *= 1.0 + ret
    assert chained - 1.0 == pytest.approx(summary.twrr)
    assert summary.best_day is not None and summary.best_day > 0
    assert summary.worst_day is not None and summary.worst_day < 0
    assert 0.0 < summary.daily_win_rate < 1.0
    assert 0.0 <= summary.yearly_win_rate <= 1.0
    assert summary.avg_drawdown < 0.0
    assert summary.avg_drawdown_days > 0.0
    assert summary.longest_drawdown_days >= 20
    assert summary.profit_factor is not None and summary.profit_factor > 1.0
    assert summary.payoff_ratio is not None and summary.payoff_ratio > 0.0
    assert summary.skew is not None
    assert summary.kurtosis is not None
    assert summary.time_in_market == pytest.approx(1.0)


def test_time_in_market_respects_explicit_exposure() -> None:
    dates = (date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
    equity = np.array([100.0, 100.0, 105.0, 105.0], dtype=np.float64)

    summary = summarize(dates, equity, 100.0, (), time_in_market=0.5)

    assert summary.time_in_market == pytest.approx(0.5)
    assert summary.daily_win_rate == pytest.approx(1.0)


def test_monthly_frequency_annualizes_with_sqrt_12_and_matches_rf_series() -> None:
    dates = tuple(date(2015 + i // 12, (i % 12) + 1, 28) for i in range(61))
    rng = np.random.default_rng(7)
    monthly_rets = rng.normal(0.008, 0.032, size=60)
    bench_rets = rng.normal(0.007, 0.035, size=60)
    equity = np.concatenate(([100.0], 100.0 * np.cumprod(1.0 + monthly_rets)))
    bench = np.concatenate(([100.0], 100.0 * np.cumprod(1.0 + bench_rets)))

    rf_annual = 0.03
    rf_series = np.full(60, rf_annual / 12.0, dtype=np.float64)

    summary_const = summarize(
        dates,
        equity,
        100.0,
        (),
        benchmark_prices=bench,
        risk_free_rate=rf_annual,
    )
    summary_series = summarize(
        dates,
        equity,
        100.0,
        (),
        benchmark_prices=bench,
        risk_free_series=rf_series,
    )

    expected_vol = float(np.std(monthly_rets, ddof=1) * np.sqrt(12.0))
    expected_sharpe = float((np.mean(monthly_rets) * 12.0 - rf_annual) / expected_vol)
    expected_te = float(np.std(monthly_rets - bench_rets, ddof=1) * np.sqrt(12.0))

    assert summary_const.bar_frequency == "monthly"
    assert summary_const.volatility == pytest.approx(expected_vol, rel=1e-6)
    assert summary_const.sharpe == pytest.approx(expected_sharpe, rel=1e-6)
    assert summary_series.sharpe == pytest.approx(summary_const.sharpe, rel=1e-6)
    assert summary_series.sortino == pytest.approx(summary_const.sortino, rel=1e-6)
    assert summary_const.tracking_error == pytest.approx(expected_te, rel=1e-6)
    assert summary_series.alpha == pytest.approx(summary_const.alpha, rel=1e-6)


def test_weekly_frequency_inference_and_explicit_override() -> None:
    start = date(2020, 1, 3)
    dates = tuple(start + timedelta(days=7 * i) for i in range(53))
    rng = np.random.default_rng(11)
    rets = rng.normal(0.002, 0.015, size=52)
    equity = np.concatenate(([100.0], 100.0 * np.cumprod(1.0 + rets)))

    auto_summary = summarize(dates, equity, 100.0, ())
    assert auto_summary.bar_frequency == "weekly"
    assert auto_summary.volatility == pytest.approx(
        float(np.std(rets, ddof=1) * np.sqrt(52.0)), rel=1e-6
    )

    override_summary = summarize(dates, equity, 100.0, (), frequency="monthly")
    assert override_summary.bar_frequency == "monthly"
    assert override_summary.volatility == pytest.approx(
        float(np.std(rets, ddof=1) * np.sqrt(12.0)), rel=1e-6
    )
