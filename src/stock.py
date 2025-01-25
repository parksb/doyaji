class Stock:
    ticker: str

    def __init__(self, ticker: str):
        self.ticker = ticker

    def __hash__(self):
        return hash(self.ticker)

    def __eq__(self, other):
        return hash(self) == hash(other)

    def __str__(self):
        return f"{self.ticker}"
