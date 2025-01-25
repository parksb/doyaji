import matplotlib.pyplot as plt
import yfinance as yf
import pandas as pd

from hashdict import HashDict
from stock import Stock


class StockInMarket(Stock):
    close: float

    def __init__(self, ticker: str, close: float):
        super().__init__(ticker)
        self.close = close


class Market:
    stocks: set[str]
    ticks: dict[str, HashDict[StockInMarket]]
    start_date: str
    end_date: str

    def __init__(self, duration: tuple[str, str]):
        self.stocks = set()
        self.start_date = duration[0]
        self.end_date = duration[1]
        self.ticks = {}
        for date in [
            date.strftime("%Y-%m-%d")
            for date in pd.date_range(start=self.start_date, end=self.end_date)
        ]:
            self.ticks[date] = HashDict()

    def stock(self, ticker: str, date: str):
        if ticker not in self.stocks:
            self.add_stock(ticker)
        if date in self.ticks and ticker in self.ticks[date]:
            return self.ticks[date][ticker]
        return None

    def add_stock(self, ticker: str):
        if ticker not in self.stocks:
            data = yf.Ticker(ticker).history(start=self.start_date, end=self.end_date)
            dates = data.index.map(lambda x: x.strftime("%Y-%m-%d")).tolist()
            closes = data["Close"].tolist()
            for i in range(len(dates)):
                self.ticks[dates[i]][ticker] = StockInMarket(ticker, closes[i])
            self.stocks.add(ticker)

    def show_chart(self):
        dates = list(self.ticks.keys())

        ticker_to_closes = {}
        for date in dates:
            for stock in self.ticks[date]:
                if stock.ticker not in ticker_to_closes:
                    ticker_to_closes[stock.ticker] = []
                ticker_to_closes[stock.ticker].append(stock.close)

        for ticker, closes in ticker_to_closes.items():
            plt.plot(dates, closes, label=ticker)

        plt.xticks(rotation=-45)
        plt.legend()
        plt.show()
