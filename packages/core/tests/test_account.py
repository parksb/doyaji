from datetime import date

import pytest

from doyaji.account import Account
from doyaji.models import DoyajiError

DAY = date(2024, 1, 2)


def test_buy_updates_average_cost_and_dunders() -> None:
    account = Account(1000.0, fractional=False)
    account.buy("AAPL", 100.0, 5, on=DAY)
    account.buy("AAPL", 200.0, 1, on=DAY)

    assert len(account) == 1
    assert "AAPL" in account
    assert account["AAPL"].shares == 6.0
    assert account["AAPL"].avg_cost == pytest.approx(700.0 / 6.0)
    assert account.cash == pytest.approx(300.0)


def test_sell_updates_cash_and_clears_zero_position() -> None:
    account = Account(1000.0, fractional=False)
    account.buy("AAPL", 100.0, 5, on=DAY)
    account.sell("AAPL", 120.0, 2, on=DAY)

    assert account["AAPL"].shares == 3.0
    assert account.cash == pytest.approx(740.0)

    account.sell("AAPL", 120.0, 3, on=DAY)
    assert "AAPL" not in account
    assert len(account) == 0


def test_equity_includes_cash_and_holdings() -> None:
    account = Account(1000.0)
    account.buy("VOO", 100.0, 4.0, on=DAY)

    assert account.equity({"VOO": 125.0}) == pytest.approx(1100.0)


def test_rebalance_fractional_with_fees_and_slippage() -> None:
    account = Account(10_000.0, fractional=True, fee_bps=10.0, slippage_bps=5.0)
    prices = {"VOO": 100.0, "VGIT": 50.0}

    trades = account.rebalance({"VOO": 0.6, "VGIT": 0.4}, prices, on=DAY)
    assert len(trades) == 2

    weights = account.weights(prices)
    assert weights["VOO"] == pytest.approx(0.6, abs=1e-3)
    assert weights["VGIT"] == pytest.approx(0.4, abs=1e-3)
    assert account.cash >= 0.0

    new_prices = {"VOO": 200.0, "VGIT": 50.0}
    rebal_trades = account.rebalance({"VOO": 0.6, "VGIT": 0.4}, new_prices, on=DAY)
    assert any(t.side == "sell" and t.ticker == "VOO" for t in rebal_trades)
    assert any(t.side == "buy" and t.ticker == "VGIT" for t in rebal_trades)

    new_weights = account.weights(new_prices)
    assert new_weights["VOO"] == pytest.approx(0.6, abs=1e-2)
    assert new_weights["VGIT"] == pytest.approx(0.4, abs=1e-2)


def test_rebalance_integer_mode_keeps_residual_cash() -> None:
    account = Account(1_000.0, fractional=False)
    prices = {"VOO": 333.0, "VGIT": 120.0}

    account.rebalance({"VOO": 0.6, "VGIT": 0.4}, prices, on=DAY)

    assert account["VOO"].shares == 1.0
    assert account["VGIT"].shares == 3.0
    assert account.cash == pytest.approx(1000.0 - 333.0 - 360.0)


def test_deposit_and_withdraw_record_cashflows() -> None:
    account = Account(500.0)
    account.deposit(250.0, on=DAY)
    account.withdraw(100.0, on=DAY)

    assert account.cash == pytest.approx(650.0)
    assert [cf.amount for cf in account.cashflows] == [250.0, -100.0]

    with pytest.raises(DoyajiError) as exc_info:
        account.withdraw(10_000.0, on=DAY)
    assert exc_info.value.code == "INSUFFICIENT_CASH"


def test_invest_cash_buys_underweight_assets_without_selling() -> None:
    account = Account(10_000.0)
    account.rebalance({"VOO": 0.6, "VGIT": 0.4}, {"VOO": 100.0, "VGIT": 100.0}, on=DAY)

    account.deposit(1_000.0, on=DAY)
    trades = account.invest_cash(
        {"VOO": 0.6, "VGIT": 0.4},
        {"VOO": 150.0, "VGIT": 100.0},
        on=DAY,
    )

    assert len(trades) == 1
    assert trades[0].side == "buy"
    assert trades[0].ticker == "VGIT"
    assert account.cash == pytest.approx(0.0, abs=1e-6)


def test_raise_cash_sells_overweight_first_and_covers_costs() -> None:
    account = Account(10_000.0, fee_bps=10.0, slippage_bps=5.0)
    account.rebalance({"VOO": 0.6, "VGIT": 0.4}, {"VOO": 100.0, "VGIT": 100.0}, on=DAY)

    trades = account.raise_cash(
        1_000.0,
        {"VOO": 150.0, "VGIT": 100.0},
        on=DAY,
        target_weights={"VOO": 0.6, "VGIT": 0.4},
    )

    assert len(trades) == 1
    assert trades[0].side == "sell"
    assert trades[0].ticker == "VOO"
    assert account.cash == pytest.approx(1_000.0, abs=1e-4)


def test_accrue_interest_grows_cash_without_recording_cashflow() -> None:
    account = Account(10_000.0)
    earned = account.accrue_interest(0.001)

    assert earned == pytest.approx(10.0)
    assert account.cash == pytest.approx(10_010.0)
    assert account.cashflows == ()
