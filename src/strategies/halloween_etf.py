from strategy import Strategy


class HalloweenEtfStrategy(Strategy):
    def __init__(self, account, market):
        super().__init__(account, market)
        self.last_date = None

    def run(self, date: str):
        # if date.endswith("-30"):
        #     stock = self.market.stock('IVV', date)
        #     if stock is not None:
        #         try:
        #             self.account.sell('IVV', stock.close, 1)
        #         except:
        #             pass
        if self.last_date is None or self.last_date.split("-")[1] != date.split("-")[1]:
            stock = self.market.stock("IVV", date)
            if stock is not None:
                self.account.buy("IVV", stock.close, 10)
                self.last_date = date
