from market import Market
from strategy import Strategy


class Tester:
    market: Market
    strategy: Strategy

    def __init__(self, market: Market, strategy: Strategy):
        self.market = market
        self.strategy = strategy
