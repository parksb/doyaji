import matplotlib.pyplot as plt

from account import Account
from market import Market
from strategy import Strategy
from tester import Tester
from strategies.halloween_etf import HalloweenEtfStrategy


market = Market(("2024-01-01", "2025-01-01"))
account = Account(90000)
strategy = HalloweenEtfStrategy(account, market)
tester = Tester(market, strategy)

tester.run()

print(account.balance)
print(account.evaluate(market, "2024-12-19"))
