import unittest

from hashdict import HashDict
from market import Market
from stock import Stock


class StockInAccount(Stock):
    avg_price: float
    purchase_price: float
    quantity: int

    def __init__(self, ticker, price, quantity):
        super().__init__(ticker)
        self.avg_price = price
        self.purchase_price = price * quantity
        self.quantity = quantity


class Account:
    stocks: HashDict[StockInAccount]
    balance: float

    def __init__(self, balance: float):
        self.balance = balance
        self.stocks = HashDict()

    def evaluate(self, market: Market, date: str):
        ret = 0
        for stock in self.stocks.values():
            market_stock = market.stock(stock.ticker, date)
            if market_stock is not None:
                stock_price = market_stock.close
                ret += stock_price * stock.quantity
        return ret

    def deposit(self, amount: float):
        self.balance += amount

    def buy(self, ticker: str, price: float, quantity: int):
        if price * quantity > self.balance:
            raise ValueError(f"Not enough balance to buy {quantity} shares of {ticker}")
        self.balance -= price * quantity
        if ticker in self.stocks:
            stock = self.stocks[ticker]
            stock.quantity += quantity
            stock.purchase_price += price * quantity
            stock.avg_price = stock.purchase_price / stock.quantity
        else:
            self.stocks[ticker] = StockInAccount(ticker, price, quantity)

    def sell(self, ticker: str, price: float, quantity: int):
        if ticker not in self.stocks:
            raise ValueError(f"No stock with ticker {ticker} in account")
        stock = self.stocks[ticker]
        if stock.quantity < quantity:
            raise ValueError(f"Not enough shares of {ticker} to sell {quantity}")
        stock.quantity -= quantity
        stock.purchase_price -= stock.avg_price * quantity
        self.balance += price * quantity
        if stock.quantity == 0:
            del self.stocks[ticker]


class AccountTests(unittest.TestCase):
    def test_buy_basic(self):
        account = Account(1000)
        account.buy("AAPL", 100, 1)
        account.buy("AAPL", 100, 1)
        self.assertEqual(account.stocks["AAPL"].quantity, 2)
        self.assertEqual(account.stocks["AAPL"].avg_price, 100)

    def test_buy_purchase_price(self):
        account = Account(1000)
        account.buy("AAPL", 100, 5)
        account.buy("AAPL", 200, 1)
        self.assertEqual(account.stocks["AAPL"].quantity, 6)
        self.assertEqual(round(account.stocks["AAPL"].avg_price, 1), 116.7)

    def test_sell_basic(self):
        account = Account(1000)
        account.buy("AAPL", 100, 5)
        account.sell("AAPL", 100, 2)
        self.assertEqual(account.stocks["AAPL"].quantity, 3)


if __name__ == "__main__":
    unittest.main()
