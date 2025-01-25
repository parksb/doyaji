from account import Account
from market import Market


class Strategy:
    market: Market
    account: Account

    def __init__(self, account: Account, market: Market):
        self.account = account
        self.market = market

    def run(self, date: str):
        raise NotImplementedError
