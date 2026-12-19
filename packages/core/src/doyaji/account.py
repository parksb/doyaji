from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from datetime import date

from doyaji.models import Cashflow, DoyajiError, Position, Trade

_DUST = 1e-9


class Account:
    """Mutable portfolio account tracking cash, positions, trades, and cashflows."""

    def __init__(
        self,
        cash: float,
        *,
        fractional: bool = True,
        fee_bps: float = 0.0,
        slippage_bps: float = 0.0,
    ) -> None:
        if cash < 0:
            raise DoyajiError("INVALID_CAPITAL", f"Initial cash must be non-negative (got {cash}).")
        if fee_bps < 0 or slippage_bps < 0:
            raise DoyajiError("INVALID_COST", "fee_bps and slippage_bps must be non-negative.")

        self._cash = float(cash)
        self._fractional = fractional
        self._fee_rate = fee_bps / 10_000.0
        self._slippage_rate = slippage_bps / 10_000.0
        self._positions: dict[str, Position] = {}
        self._trades: list[Trade] = []
        self._cashflows: list[Cashflow] = []

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def positions(self) -> dict[str, Position]:
        return dict(self._positions)

    @property
    def trades(self) -> tuple[Trade, ...]:
        return tuple(self._trades)

    @property
    def cashflows(self) -> tuple[Cashflow, ...]:
        return tuple(self._cashflows)

    def deposit(self, amount: float, *, on: date) -> None:
        """Add cash to the account and record an inflow for XIRR/Dietz tracking."""
        if amount <= 0:
            raise DoyajiError("INVALID_CASHFLOW", f"Deposit must be positive (got {amount}).")
        self._cash += float(amount)
        self._cashflows.append(Cashflow(date=on, amount=float(amount)))

    def withdraw(self, amount: float, *, on: date) -> None:
        """Remove cash from the account and record an outflow for XIRR/Dietz tracking."""
        if amount <= 0:
            raise DoyajiError("INVALID_CASHFLOW", f"Withdrawal must be positive (got {amount}).")
        if amount > self._cash + _DUST:
            raise DoyajiError(
                "INSUFFICIENT_CASH",
                f"Cannot withdraw {amount:.2f} with cash balance {self._cash:.2f}.",
            )
        self._cash = max(0.0, self._cash - float(amount))
        self._cashflows.append(Cashflow(date=on, amount=-float(amount)))

    def buy(self, ticker: str, price: float, shares: float, *, on: date) -> Trade:
        """Purchase shares at market price plus configured slippage and fee."""
        symbol = _normalize_ticker(ticker)
        qty = _validate_quantity(shares, fractional=self._fractional)
        _validate_price(symbol, price)

        fill_price = price * (1.0 + self._slippage_rate)
        notional = fill_price * qty
        fee = notional * self._fee_rate
        total_cost = notional + fee

        if total_cost > self._cash + 1e-6:
            raise DoyajiError(
                "INSUFFICIENT_CASH",
                f"Not enough cash to buy {qty:g} shares of {symbol} "
                f"(need {total_cost:.2f}, have {self._cash:.2f}).",
            )

        self._cash = max(0.0, self._cash - total_cost)
        self._positions[symbol] = _merge_buy(self._positions.get(symbol), symbol, qty, fill_price)

        trade = Trade(
            date=on,
            ticker=symbol,
            side="buy",
            shares=qty,
            price=fill_price,
            fee=fee,
        )
        self._trades.append(trade)
        return trade

    def sell(self, ticker: str, price: float, shares: float, *, on: date) -> Trade:
        """Sell shares at market price minus configured slippage and fee."""
        symbol = _normalize_ticker(ticker)
        qty = _validate_quantity(shares, fractional=self._fractional)
        _validate_price(symbol, price)

        current = self._positions.get(symbol)
        if current is None or qty > current.shares + _DUST:
            held = 0.0 if current is None else current.shares
            raise DoyajiError(
                "INSUFFICIENT_SHARES",
                f"Not enough shares of {symbol} to sell {qty:g} (held {held:g}).",
            )

        actual_qty = min(qty, current.shares)
        fill_price = price * (1.0 - self._slippage_rate)
        notional = fill_price * actual_qty
        fee = notional * self._fee_rate
        self._cash += notional - fee

        remaining = current.shares - actual_qty
        if remaining <= _DUST:
            del self._positions[symbol]
        else:
            self._positions[symbol] = Position(
                ticker=symbol,
                shares=remaining,
                avg_cost=current.avg_cost,
            )

        trade = Trade(
            date=on,
            ticker=symbol,
            side="sell",
            shares=actual_qty,
            price=fill_price,
            fee=fee,
        )
        self._trades.append(trade)
        return trade

    def rebalance(
        self,
        target_weights: Mapping[str, float],
        prices: Mapping[str, float],
        *,
        on: date,
    ) -> list[Trade]:
        """Rebalance holdings toward target weights, selling overweight assets before buying."""
        targets = {_normalize_ticker(k): float(v) for k, v in target_weights.items() if v > 0}
        total_weight = sum(targets.values())
        if total_weight > 1.0 + 1e-6:
            raise DoyajiError(
                "WEIGHTS_EXCEED_ONE",
                f"Target weights sum to {total_weight:.4f}, exceeding 1.0.",
            )

        total_equity = self.equity(prices)
        if total_equity <= _DUST:
            return []

        executed: list[Trade] = []
        executed.extend(self._execute_sells(targets, prices, total_equity, on=on))
        executed.extend(self._execute_buys(targets, prices, total_equity, on=on))
        return executed

    def scale_all(self, factor: float) -> None:
        """Proportionally scale cash and all open positions by factor during sleeve rebalance."""
        if factor < 0:
            raise DoyajiError("INVALID_SCALE", f"Scale factor must be non-negative (got {factor}).")
        self._cash *= factor
        if factor <= _DUST:
            self._positions.clear()
            return
        self._positions = {
            ticker: Position(
                ticker=pos.ticker,
                shares=pos.shares * factor,
                avg_cost=pos.avg_cost,
            )
            for ticker, pos in self._positions.items()
        }

    def equity(self, prices: Mapping[str, float]) -> float:
        """Compute total account equity (cash plus mark-to-market holdings)."""
        holdings = sum(
            pos.shares * _require_price(ticker, prices) for ticker, pos in self._positions.items()
        )
        return self._cash + holdings

    def weights(self, prices: Mapping[str, float]) -> dict[str, float]:
        """Return current portfolio weights by ticker (excluding cash)."""
        total = self.equity(prices)
        if total <= _DUST:
            return {}
        return {
            ticker: (pos.shares * _require_price(ticker, prices)) / total
            for ticker, pos in self._positions.items()
        }

    def __len__(self) -> int:
        return len(self._positions)

    def __contains__(self, ticker: str) -> bool:
        return _normalize_ticker(ticker) in self._positions

    def __getitem__(self, ticker: str) -> Position:
        return self._positions[_normalize_ticker(ticker)]

    def __iter__(self) -> Iterator[Position]:
        return iter(self._positions.values())

    def _execute_sells(
        self,
        targets: Mapping[str, float],
        prices: Mapping[str, float],
        total_equity: float,
        *,
        on: date,
    ) -> list[Trade]:
        trades: list[Trade] = []
        for ticker in list(self._positions.keys()):
            pos = self._positions[ticker]
            price = _require_price(ticker, prices)
            target_weight = targets.get(ticker, 0.0)
            target_value = total_equity * target_weight
            current_value = pos.shares * price

            if target_weight == 0.0:
                trades.append(self.sell(ticker, price, pos.shares, on=on))
                continue

            excess_value = current_value - target_value
            if excess_value <= _DUST:
                continue

            raw_shares = min(excess_value / price, pos.shares)
            qty = raw_shares if self._fractional else float(math.floor(raw_shares))
            if qty > _DUST:
                trades.append(self.sell(ticker, price, qty, on=on))
        return trades

    def _execute_buys(
        self,
        targets: Mapping[str, float],
        prices: Mapping[str, float],
        total_equity: float,
        *,
        on: date,
    ) -> list[Trade]:
        deficits: list[tuple[str, float, float]] = []
        cost_factor = (1.0 + self._slippage_rate) * (1.0 + self._fee_rate)

        for ticker, weight in targets.items():
            price = _require_price(ticker, prices)
            current_value = (
                self._positions[ticker].shares * price if ticker in self._positions else 0.0
            )
            deficit = total_equity * weight - current_value
            if deficit > _DUST:
                deficits.append((ticker, price, deficit))

        if not deficits or self._cash <= _DUST:
            return []

        needed_cash = sum(deficit * cost_factor for _, _, deficit in deficits)
        scale = min(1.0, self._cash / needed_cash) if needed_cash > _DUST else 0.0
        trades: list[Trade] = []

        for ticker, price, deficit in deficits:
            spend_budget = min(deficit * cost_factor * scale, self._cash)
            raw_shares = spend_budget / (price * cost_factor)
            qty = raw_shares if self._fractional else float(math.floor(raw_shares))
            if qty > _DUST:
                trades.append(self.buy(ticker, price, qty, on=on))
        return trades


def _normalize_ticker(ticker: str) -> str:
    symbol = ticker.strip().upper()
    if not symbol:
        raise DoyajiError("INVALID_TICKER", "Ticker symbol cannot be blank.")
    return symbol


def _validate_price(ticker: str, price: float) -> None:
    if price <= 0 or not math.isfinite(price):
        raise DoyajiError("INVALID_PRICE", f"Invalid price for {ticker}: {price}.")


def _validate_quantity(shares: float, *, fractional: bool) -> float:
    if shares <= _DUST or not math.isfinite(shares):
        raise DoyajiError("INVALID_QUANTITY", f"Share quantity must be positive (got {shares}).")
    if not fractional and abs(shares - round(shares)) > _DUST:
        raise DoyajiError(
            "FRACTIONAL_DISABLED",
            f"Fractional share quantity {shares} is not allowed in integer mode.",
            hint="Use whole share counts or set fractional=True.",
        )
    return float(shares if fractional else round(shares))


def _require_price(ticker: str, prices: Mapping[str, float]) -> float:
    if ticker not in prices:
        raise DoyajiError("MISSING_PRICE", f"No market price available for '{ticker}'.")
    price = float(prices[ticker])
    _validate_price(ticker, price)
    return price


def _merge_buy(
    current: Position | None,
    ticker: str,
    shares: float,
    price: float,
) -> Position:
    if current is None:
        return Position(ticker=ticker, shares=shares, avg_cost=price)

    total_shares = current.shares + shares
    avg_cost = (current.shares * current.avg_cost + shares * price) / total_shares
    return Position(ticker=ticker, shares=total_shares, avg_cost=avg_cost)
