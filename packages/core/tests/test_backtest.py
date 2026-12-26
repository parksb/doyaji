from datetime import date, timedelta

import numpy as np
import pytest

import doyaji
from doyaji.models import Cadence, Contribution, PortfolioSpec, PriceFrame, Rebalance


def _synthetic_frame(days: int = 400) -> PriceFrame:
    start = date(2023, 1, 2)
    dates = tuple(start + timedelta(days=i) for i in range(days))
    idx = np.arange(days, dtype=np.float64)
    voo = 100.0 * (1.12 ** (idx / 365.0)) * (1.0 + 0.05 * np.sin(idx / 15.0))
    vgit = 50.0 * (1.04 ** (idx / 365.0))
    spy = 400.0 * (1.12 ** (idx / 365.0))
    prices = np.column_stack([voo, vgit, spy])
    return PriceFrame(
        dates=dates,
        tickers=("VOO", "VGIT", "SPY"),
        prices=prices,
        provenance={"VOO": ("synthetic",), "VGIT": ("synthetic",), "SPY": ("synthetic",)},
    )


def test_run_portfolio_spec_with_dca_and_benchmark() -> None:
    frame = _synthetic_frame(400)
    spec = PortfolioSpec(
        name="balanced",
        weights={"VOO": 0.6, "VGIT": 0.4},
        rebalance=Rebalance.QUARTERLY,
        initial_capital=10_000.0,
        contribution=Contribution(amount=500.0, cadence=Cadence.MONTHLY),
        benchmark="SPY",
    )

    result = doyaji.run(spec, prices=frame, rolling_years=(1,))

    assert result.name == "balanced"
    assert result.net_contributed > 10_000.0
    assert result.final_equity > result.net_contributed
    assert result.summary.beta is not None
    assert result.summary.xirr is not None
    assert "1y" in result.summary.rolling
    assert result.execution is not None
    assert result.execution.rebalance == "quarterly"
    assert result.execution.target_weights == {"VOO": 0.6, "VGIT": 0.4}
    assert result.execution.annual_turnover > 0.0
    assert "VOO" in result.correlations and "VGIT" in result.correlations["VOO"]


def test_context_enforces_look_ahead_guard_and_read_only_history() -> None:
    frame = _synthetic_frame(30)
    observed_lengths: list[int] = []

    def trend(ctx: doyaji.Context) -> dict[str, float] | None:
        hist = ctx.history("VOO")
        observed_lengths.append(len(hist))
        with pytest.raises(ValueError):
            hist[0] = 999.0
        return {"VOO": 0.5, "VGIT": 0.5} if len(hist) == 1 else None

    result = doyaji.run(trend, prices=frame, tickers=["VOO", "VGIT"])

    assert observed_lengths == list(range(1, 31))
    assert result.final_equity > 0


def test_compare_runs_mixed_strategies_on_single_price_frame() -> None:
    frame = _synthetic_frame(200)

    def pure_fn(ctx: doyaji.Context) -> dict[str, float] | None:
        return {"VOO": 1.0} if len(ctx.history("VOO")) == 1 else None

    comparison = doyaji.compare(
        {
            "sixty_forty": doyaji.Allocation({"VOO": 0.6, "VGIT": 0.4}, rebalance="monthly"),
            "all_equity": pure_fn,
        },
        prices=frame,
        benchmark="SPY",
    )

    assert [r.name for r in comparison.results] == ["sixty_forty", "all_equity"]
    assert comparison.results[1].summary.cagr > comparison.results[0].summary.cagr


def test_halloween_example_runs_headlessly() -> None:
    start = date(2024, 1, 2)
    dates = tuple(start + timedelta(days=i) for i in range(95))
    ivv = np.linspace(500.0, 540.0, len(dates), dtype=np.float64).reshape(-1, 1)
    frame = PriceFrame(dates=dates, tickers=("IVV",), prices=ivv)

    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "examples" / "halloween.py"
    mod_spec = spec_from_file_location("halloween", path)
    assert mod_spec is not None and mod_spec.loader is not None
    mod = module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    result = doyaji.run(mod.Halloween(), prices=frame, initial_capital=90_000.0, fractional=False)

    assert len(result.trades) >= 4
    assert result.final_equity > 90_000.0


def test_fx_conversion_and_cpi_real_deflation_exact_math() -> None:
    dates = (date(2024, 1, 1), date(2024, 12, 31))
    prices = np.array(
        [
            [100.0, 1300.0, 300.0],
            [110.0, 1430.0, 312.0],
        ],
        dtype=np.float64,
    )
    frame = PriceFrame(
        dates=dates,
        tickers=("VOO", "KRW=X", "FRED:CPIAUCSL"),
        prices=prices,
    )

    krw_nominal = doyaji.run(
        doyaji.buy_and_hold({"VOO": 1.0}),
        prices=frame,
        initial_capital=130_000.0,
        currency="KRW",
    )
    assert krw_nominal.currency == "KRW"
    assert krw_nominal.initial_capital == pytest.approx(130_000.0)
    assert krw_nominal.final_equity == pytest.approx(157_300.0)
    assert krw_nominal.summary.twrr == pytest.approx(0.21)

    usd_real = doyaji.run(
        doyaji.buy_and_hold({"VOO": 1.0}),
        prices=frame,
        initial_capital=100.0,
        currency="USD",
        real=True,
    )
    assert usd_real.real is True
    assert usd_real.summary.twrr == pytest.approx(1.10 / 1.04 - 1.0)


def test_composite_combines_independent_and_rebalanced_sleeves() -> None:
    frame = _synthetic_frame(400)
    sleeve_a = doyaji.buy_and_hold({"VOO": 1.0}, name="equity")
    sleeve_b = doyaji.buy_and_hold({"VGIT": 1.0}, name="bond")

    independent = doyaji.Composite(
        {"equity": sleeve_a, "bond": sleeve_b},
        weights={"equity": 0.6, "bond": 0.4},
        rebalance="none",
        name="multi_account",
    )
    res_ind = doyaji.run(independent, prices=frame, initial_capital=10_000.0)
    res_eq = doyaji.run(doyaji.buy_and_hold({"VOO": 1.0}), prices=frame, initial_capital=6_000.0)
    res_bd = doyaji.run(doyaji.buy_and_hold({"VGIT": 1.0}), prices=frame, initial_capital=4_000.0)

    assert res_ind.final_equity == pytest.approx(res_eq.final_equity + res_bd.final_equity)

    rebalanced = doyaji.Composite(
        {
            "equity": doyaji.buy_and_hold({"VOO": 1.0}),
            "bond": doyaji.buy_and_hold({"VGIT": 1.0}),
        },
        weights={"equity": 0.6, "bond": 0.4},
        rebalance="quarterly",
        name="rebal_composite",
    )
    res_reb = doyaji.run(
        rebalanced,
        prices=frame,
        initial_capital=10_000.0,
        contribution=Contribution(amount=500.0, cadence=Cadence.MONTHLY),
    )
    assert res_reb.net_contributed > 10_000.0
    assert res_reb.final_equity > res_reb.net_contributed


def test_sweep_generates_simplex_grid_and_ranks_results() -> None:
    frame = _synthetic_frame(300)
    comparison = doyaji.sweep(
        ["VOO", "VGIT"],
        step=25,
        rebalances=("quarterly", "yearly"),
        sort_by="cagr",
        top=3,
        prices=frame,
    )

    assert len(comparison.results) == 3
    cagrs = [r.summary.cagr for r in comparison.results]
    assert cagrs == sorted(cagrs, reverse=True)
    assert comparison.results[0].name.startswith("VOO:100@")


def test_sweep_guards_excessive_combinations() -> None:
    with pytest.raises(doyaji.DoyajiError) as exc_info:
        doyaji.sweep(["A", "B", "C", "D"], step=5, max_combos=50)
    assert exc_info.value.code == "SWEEP_TOO_LARGE"


def test_withdrawal_liquidates_holdings_and_warns_on_depletion() -> None:
    frame = _synthetic_frame(200)
    spec = PortfolioSpec(
        name="retirement",
        weights={"VOO": 0.6, "VGIT": 0.4},
        rebalance=Rebalance.NONE,
        initial_capital=10_000.0,
        contribution=Contribution(amount=-2_500.0, cadence=Cadence.MONTHLY),
    )

    result = doyaji.run(spec, prices=frame)

    assert result.net_contributed < 10_000.0
    assert any(t.side == "sell" for t in result.trades)
    assert result.final_equity == pytest.approx(0.0, abs=1e-6)
    assert any("depleted" in w for w in result.warnings)


def test_dca_invests_immediately_without_periodic_rebalance() -> None:
    frame = _synthetic_frame(180)
    spec = PortfolioSpec(
        name="dca_no_rebal",
        weights={"VOO": 0.6, "VGIT": 0.4},
        rebalance=Rebalance.NONE,
        initial_capital=10_000.0,
        contribution=Contribution(amount=1_000.0, cadence=Cadence.MONTHLY),
    )

    result = doyaji.run(spec, prices=frame)

    assert not any(t.side == "sell" for t in result.trades)
    buy_dates = {t.date for t in result.trades if t.side == "buy"}
    assert len(buy_dates) >= 6


def test_composite_sleeve_rebalance_charges_real_fees_and_records_trades() -> None:
    frame = _synthetic_frame(400)
    comp_zero = doyaji.Composite(
        {
            "equity": doyaji.buy_and_hold({"VOO": 1.0}),
            "bond": doyaji.buy_and_hold({"VGIT": 1.0}),
        },
        weights={"equity": 0.6, "bond": 0.4},
        rebalance="quarterly",
    )
    comp_fee = doyaji.Composite(
        {
            "equity": doyaji.buy_and_hold({"VOO": 1.0}),
            "bond": doyaji.buy_and_hold({"VGIT": 1.0}),
        },
        weights={"equity": 0.6, "bond": 0.4},
        rebalance="quarterly",
    )

    res_zero = doyaji.run(comp_zero, prices=frame, initial_capital=10_000.0, fee_bps=0.0)
    res_fee = doyaji.run(comp_fee, prices=frame, initial_capital=10_000.0, fee_bps=50.0)

    assert res_fee.execution is not None
    assert res_fee.execution.total_fees > 0.0
    assert res_fee.execution.annual_turnover > 0.0
    assert any(t.side == "sell" for t in res_fee.trades)
    assert res_fee.final_equity < res_zero.final_equity


def test_warmup_days_prefetches_history_and_aligns_start_date() -> None:
    frame = _synthetic_frame(80)
    eval_start = frame.dates[25]
    seen_first_len: list[int] = []

    def sma_20(ctx: doyaji.Context) -> dict[str, float] | None:
        hist = ctx.history("VOO", 20)
        if not seen_first_len:
            seen_first_len.append(len(hist))
        if len(hist) < 20:
            return None
        return {"VOO": 1.0} if float(hist[-1]) >= float(hist.mean()) else {"VGIT": 1.0}

    sma_20_strat = doyaji.adapt(sma_20, name="sma", tickers=["VOO", "VGIT"], warmup_days=20)

    comparison = doyaji.compare(
        {"sma": sma_20_strat, "bh": doyaji.buy_and_hold({"VOO": 1.0})},
        prices=frame,
        tickers=["VOO", "VGIT"],
        start=eval_start,
    )

    sma_res, bh_res = comparison.results
    assert seen_first_len == [20]
    assert sma_res.start == eval_start
    assert bh_res.start == eval_start
    assert sma_res.summary.time_in_market == pytest.approx(1.0)
    assert sma_res.warnings == []

    short_res = doyaji.run(
        sma_20_strat,
        prices=frame,
        tickers=["VOO", "VGIT"],
        start=frame.dates[5],
    )
    assert any("Insufficient warmup" in w for w in short_res.warnings)


def test_next_close_execution_defers_orders_to_next_bar() -> None:
    start = date(2024, 1, 2)
    dates = tuple(start + timedelta(days=i) for i in range(6))
    voo = np.array([100.0, 100.0, 80.0, 110.0, 110.0, 110.0], dtype=np.float64).reshape(-1, 1)
    frame = PriceFrame(dates=dates, tickers=("VOO",), prices=voo)

    def buy_dip(ctx: doyaji.Context) -> dict[str, float] | None:
        return {"VOO": 1.0} if ctx.price("VOO") <= 85.0 and "VOO" not in ctx.account else None

    res_close = doyaji.run(buy_dip, prices=frame, tickers=["VOO"], execution="close")
    res_next = doyaji.run(buy_dip, prices=frame, tickers=["VOO"], execution="next_close")

    assert res_close.trades[0].date == dates[2]
    assert res_close.trades[0].price == pytest.approx(80.0)
    assert res_next.trades[0].date == dates[3]
    assert res_next.trades[0].price == pytest.approx(110.0)
    assert res_next.execution is not None
    assert res_next.execution.execution == "next_close"
    assert res_close.final_equity > res_next.final_equity


def test_time_varying_risk_free_rate_and_cash_yield() -> None:
    start = date(2024, 1, 2)
    days = 260
    dates = tuple(start + timedelta(days=i) for i in range(days))
    idx = np.arange(days, dtype=np.float64)
    voo = 100.0 * (1.10 ** (idx / 365.0)) * (1.0 + 0.02 * np.sin(idx / 10.0))
    dtb3 = np.full(days, 5.0, dtype=np.float64)
    frame = PriceFrame(
        dates=dates,
        tickers=("VOO", "FRED:DTB3"),
        prices=np.column_stack([voo, dtb3]),
    )

    def hold_cash(ctx: doyaji.Context) -> dict[str, float] | None:
        return None

    res_cash = doyaji.run(
        hold_cash,
        prices=frame,
        tickers=["VOO"],
        initial_capital=10_000.0,
        risk_free_rate="FRED:DTB3",
        cash_yield="rf",
    )
    res_zero_rf = doyaji.run(
        doyaji.buy_and_hold({"VOO": 1.0}),
        prices=frame,
        risk_free_rate=0.0,
    )
    res_tbill_rf = doyaji.run(
        doyaji.buy_and_hold({"VOO": 1.0}),
        prices=frame,
        risk_free_rate="FRED:DTB3",
    )

    expected_growth = (1.0 + 0.05 / 365.0) ** (days - 1)
    assert res_cash.final_equity == pytest.approx(10_000.0 * expected_growth, rel=1e-4)
    assert res_tbill_rf.summary.sharpe < res_zero_rf.summary.sharpe
    assert "FRED:DTB3" not in res_tbill_rf.correlations
    assert res_cash.execution is not None
    assert res_cash.execution.risk_free_rate == "FRED:DTB3"
    assert res_cash.execution.cash_yield == "FRED:DTB3"


def test_krw_assets_avoid_double_fx_and_support_mixed_usd_krw_portfolio(tmp_path) -> None:
    class DictProvider:
        def __init__(self, store: dict[str, dict[date, float]]) -> None:
            self.store = store

        def fetch(self, ticker: str, start: date, end: date) -> dict[date, float]:
            return {d: p for d, p in self.store.get(ticker, {}).items() if start <= d <= end}

    days = [date(2024, 1, 2) + timedelta(days=i) for i in range(40)]
    provider = DictProvider(
        {
            "360200.KS": {d: 10_000.0 * (1.0 + 0.005 * i) for i, d in enumerate(days)},
            "IVV": {d: 500.0 * (1.0 + 0.002 * i) for i, d in enumerate(days)},
            "KRW=X": {d: 1300.0 + 2.0 * i for i, d in enumerate(days)},
        }
    )
    cache_db = tmp_path / "prices.db"

    kr_auto = doyaji.run(
        doyaji.buy_and_hold({"360200.KS": 1.0}),
        start=days[0],
        end=days[-1],
        initial_capital=26_000_000.0,
        provider=provider,
        cache_path=cache_db,
    )
    kr_explicit = doyaji.run(
        doyaji.buy_and_hold({"360200.KS": 1.0}),
        start=days[0],
        end=days[-1],
        initial_capital=26_000_000.0,
        currency="KRW",
        provider=provider,
        cache_path=cache_db,
    )
    assert kr_auto.currency == "KRW"
    assert kr_explicit.currency == "KRW"
    assert kr_explicit.initial_capital == pytest.approx(26_000_000.0)
    assert kr_explicit.final_equity == pytest.approx(kr_auto.final_equity)
    assert kr_explicit.summary.twrr == pytest.approx(0.005 * 39, rel=1e-4)

    mixed = doyaji.run(
        doyaji.buy_and_hold({"IVV": 0.5, "360200.KS": 0.5}),
        start=days[0],
        end=days[-1],
        initial_capital=26_000_000.0,
        contribution=Contribution(amount=1_000_000.0, cadence=Cadence.MONTHLY),
        currency="KRW",
        provider=provider,
        cache_path=cache_db,
    )
    assert mixed.currency == "KRW"
    assert mixed.initial_capital == pytest.approx(26_000_000.0)
    assert mixed.net_contributed == pytest.approx(27_000_000.0)
    assert any("Mixed market timezones" in w for w in mixed.warnings)


def test_real_backtest_deflates_risk_free_rate_without_double_counting_inflation() -> None:
    dates = tuple(date(2015 + i // 12, (i % 12) + 1, 28) for i in range(61))
    rng = np.random.default_rng(19)
    nom_rets = rng.normal(0.008, 0.035, size=60)
    stock = np.concatenate(([100.0], 100.0 * np.cumprod(1.0 + nom_rets)))
    cpi = np.array([200.0 * (1.0025**i) for i in range(61)], dtype=np.float64)
    rf = np.full(61, 3.0, dtype=np.float64)
    frame = PriceFrame(
        dates=dates,
        tickers=("US_STOCK", "FRED:CPIAUCSL", "FRED:FFRF"),
        prices=np.column_stack([stock, cpi, rf]),
    )

    nom = doyaji.run(
        doyaji.buy_and_hold({"US_STOCK": 1.0}),
        prices=frame,
        risk_free_rate="FRED:FFRF",
    )
    real = doyaji.run(
        doyaji.buy_and_hold({"US_STOCK": 1.0}),
        prices=frame,
        risk_free_rate="FRED:FFRF",
        real=True,
    )

    assert real.summary.cagr < nom.summary.cagr
    assert real.summary.sharpe == pytest.approx(nom.summary.sharpe, abs=0.02)


def test_allocation_instance_is_reusable_across_multiple_runs() -> None:
    frame = _synthetic_frame(120)
    early_frame = PriceFrame(
        dates=frame.dates[:50],
        tickers=frame.tickers,
        prices=frame.prices[:50],
    )
    later_frame = PriceFrame(
        dates=frame.dates[60:],
        tickers=frame.tickers,
        prices=frame.prices[60:],
    )
    bh = doyaji.buy_and_hold({"VOO": 1.0})

    res1 = doyaji.run(bh, prices=early_frame, initial_capital=10_000.0)
    res2 = doyaji.run(bh, prices=early_frame, initial_capital=10_000.0)
    res3 = doyaji.run(bh, prices=later_frame, initial_capital=10_000.0)

    assert res1.final_equity == pytest.approx(res2.final_equity)
    assert len(res2.trades) == 1
    assert len(res3.trades) == 1
    assert res3.summary.time_in_market == pytest.approx(1.0)


def test_next_close_buy_caps_shares_on_overnight_gap_up() -> None:
    dates = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
    prices = np.array([[100.0], [110.0], [115.0]], dtype=np.float64)
    frame = PriceFrame(dates=dates, tickers=("VOO",), prices=prices)

    class AllInOnce:
        tickers = ("VOO",)

        def on_bar(self, ctx: doyaji.Context) -> None:
            if len(ctx.history("VOO")) == 1:
                shares = int(ctx.account.cash // ctx.price("VOO"))
                if shares > 0:
                    ctx.buy("VOO", shares)

    res = doyaji.run(
        AllInOnce(),
        prices=frame,
        initial_capital=1_000.0,
        fractional=False,
        execution="next_close",
    )

    assert len(res.trades) == 1
    assert res.trades[0].date == date(2024, 1, 3)
    assert res.trades[0].shares == 9.0
    assert res.final_equity == pytest.approx(9.0 * 115.0 + 10.0)
