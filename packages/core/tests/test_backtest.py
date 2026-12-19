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
        initial_capital=100.0,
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
