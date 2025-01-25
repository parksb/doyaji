import matplotlib.pyplot as plt

from account import Account
from market import Market
from strategy import Strategy
from tester import Tester


market = Market()
account = Account(1000)
strategy = Strategy(account)
tester = Tester(market, strategy)
