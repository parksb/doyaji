import yfinance as yf

from hashdict import HashDict
from stock import Stock


class StockInMarket(Stock):
    dates: list[int]
    prices: list[float]

    def __init__(self, ticker, price):
        super().__init__(ticker)
        self.price = price


class Market:
    duration: tuple[int, int]
    stocks: HashDict[Stock]
