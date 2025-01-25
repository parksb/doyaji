from account import Account


class Strategy:
    account: Account

    def __init__(self, account: Account):
        self.account = account
