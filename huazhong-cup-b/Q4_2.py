from __future__ import (absolute_import, division, print_function,
                        unicode_literals)

import datetime  # For datetime objects
import os.path  # To manage paths
import sys  # To find out the script name (in argv[0])
import pandas as pd
# from WindPy import w
# Import the backtrader platform
import backtrader as bt
import backtrader.analyzers as btanalyzers
import talib
import empyrical as ey

# Create a Stratey
#
# class TestStrategy(bt.Strategy):
#
#     def log(self, txt, dt=None):
#         ''' Logging function fot this strategy'''
#         dt = dt or self.datas[0].datetime.date(0)
#         print('%s, %s' % (dt.isoformat(), txt))
#
#     def __init__(self):
#         # Keep a reference to the "close" line in the data[0] dataseries
#         self.dataclose = self.datas[0].close
#         self.dataMax = self.datas[0].high
#         self.dataMin = self.datas[0].low
#         # print(self.dataclose[0])
#         # print(self.dataclose[2])
#         # To keep track of pending orders
#         self.order = None
#         self.buyprice = None
#         self.buycomm = None
#
#         # 五日移动平均线
#         self.sma5 = bt.indicators.SimpleMovingAverage(
#             self.datas[0], period=5)
#         # 十日移动平均线
#         self.sma10 = bt.indicators.SimpleMovingAverage(
#             self.datas[0], period=10)
#
#     def notify(self, order):
#         if order.status in [order.Submitted, order.Accepted]:
#             # Buy/Sell order submitted/accepted to/by broker - Nothing to do
#             return
#
#         # Check if an order has been completed
#         # Attention: broker could reject order if not enougth cash
#         if order.status in [order.Completed, order.Canceled, order.Margin]:
#             if order.isbuy():
#                 self.log('BUY EXECUTED, %.2f' % order.executed.price)
#             elif order.issell():
#                 self.log('SELL EXECUTED, %.2f' % order.executed.price)
#
#             self.bar_executed = len(self)
#
#         # Write down: no pending order
#         self.order = None
#
#     def next(self):
#         global buy_price
#         buy_price = 1526
#         global sell_num
#         sell_num = 0
#         global buy_num
#         buy_num = 0
#         global sell_price
#         sell_price = 0
#         global all_price
#         all_price = 0
#         # Simply log the closing price of the series from the reference
#         self.log('Close, %.2f' % self.dataclose[0])
#
#         # Check if an order is pending ... if yes, we cannot send a 2nd one
#         if self.order:
#             return
#
#         # Check if we are in the market
#         if not self.position:
#             if -0.5<self.dataclose[0] - buy_price<0.5 and sell_price == 0:
#                 self.log('BUY CREATE, %.2f' % self.dataclose[0])
#                 self.order = self.buy()
#                 buy_price = self.dataclose[0]
#             elif self.dataclose[0] - buy_price <-10 and sell_price != 0:
#                 buy_price = self.dataclose[0]
#                 # BUY, BUY, BUY!!! (with default parameters)
#                 self.log('BUY CREATE, %.2f' % self.dataclose[0])
#                 self.order = self.buy()
#
#
#
#         else:
#             # # Not yet ... we MIGHT BUY if ...
#             # # 还没买，如果 MA5 > MA10 说明涨势，买入
#             # if self.dataclose[0] < self.dataclose[-1]:
#             #     # current close less than previous close
#             #     if self.dataclose[-1] > self.dataclose[-2]:
#             #         if self.dataclose[-2] > self.dataclose[-3]:
#             #             # previous close less than the previous close
#             #             # BUY, BUY, BUY!!! (with default parameters)
#             #             self.log('BUY CREATE, %.2f' % self.dataclose[0])
#             #             # Keep track of the created order to avoid a 2nd order
#             if self.dataclose[0] > buy_price+10:
#                 if 5000 * self.dataclose[0] * 0.997 - 5000 * buy_price * 1.003 > 5 and sell_price == 0:
#                     # SELL, SELL, SELL!!! (with all possible default parameters)
#                     self.log('SELL CREATE, %.2f' % self.dataclose[0])
#                     # Keep track of the created order to avoid a 2nd order
#                     self.order = self.sell()
#                     sell_price = self.dataclose[0]
#                     all_price = 5000 * self.dataclose[0] * 0.997 - 5000 * buy_price * 1.003
#                     print(all_price)
#                 elif self.dataclose[0] - sell_price >= 5 and 5000 * self.dataclose[0] * 0.997 - 5000 * buy_price * 1.003 > 5:
#                     self.log('SELL CREATE, %.2f' % self.dataclose[0])
#                     self.order = self.sell()
#                     sell_price = self.dataclose[0]
#
#
#
# if __name__ == '__main__':
#     # Create a cerebro entity
#     cerebro = bt.Cerebro()
#     dataframe = pd.read_excel('数字板块信息1.xlsx', index_col=0, parse_dates=True)
#     dataframe['openinterest'] = 0
#     data = bt.feeds.PandasData(dataname=dataframe,
#                                fromdate=datetime.datetime(2022, 1, 7, 9, 35),
#                                todate=datetime.datetime(2022, 1, 7, 15, 00))
#
#     # Add a strategy
#     cerebro.addstrategy(TestStrategy)
#     cerebro.addsizer(bt.sizers.FixedSize, stake=100)
#     # Create a Data Feed
#     # parase_dates = True是为了读取csv为dataframe的时候能够自动识别datetime格式的字符串，big作为index
#     # 注意，这里最后的pandas要符合backtrader的要求的格式
#     # Add the Data Feed to Cerebro
#     cerebro.adddata(data)
#
#     # Set our desired cash start
#     cerebro.broker.setcash(1000000.0)
#     cerebro.broker.setcommission(commission=0.003)
#     # Print out the starting conditions
#     print('Starting Portfolio Value: %.2f' % cerebro.broker.getvalue())
#
#     # Run over everything
#     cerebro.run()
#
#     # Print out the final result
#     print('Final Portfolio Value: %.2f' % cerebro.broker.getvalue())
#     # Plot the result
#     cerebro.plot()
#
#
#
class Ketler(bt.Indicator):
    params = dict(ema = 20, atr = 17)
    lines = ('expo', 'atr', 'upper', 'lower')
    plotinfo = dict(subplot=False)
    plotlines = dict(
        upper = dict(ls = '--'),
        lower = dict(_samecolor = True)
    )

    def __init__(self):
        self.l.expo = bt.talib.EMA(self.datas[0].close, timeperiod=self.params.ema)
        self.l.atr = bt.talib.ATR(self.data.high, self.data.low, self.data.close, timeperiod=self.params.atr)
        self.l.upper = self.l.expo + 3.7*self.l.atr
        self.l.lower = self.l.expo - 0.58*self.l.atr


class Strategy(bt.Strategy):
    def log(self, txt, dt=None):
        ''' Logging function fot this strategy'''
        dt = dt or self.datas[0].datetime.date(0)
        print('%s, %s' % (dt.isoformat(), txt))

    def __init__(self):
        self.ketler = Ketler()
        self.close = self.data.close


    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            # Buy/Sell order submitted/accepted to/by broker - Nothing to do
            return

        # Check if an order has been completed
        # Attention: broker could reject order if not enough cash
        if order.status in [order.Completed]:
            if order.isbuy():
                self.log(
                    'BUY EXECUTED, Price: {:.2f}, Cost: {:.2f}, Comm {:.2f}'.format(
                        order.executed.price,
                        order.executed.value,
                        order.executed.comm))

                self.buyprice = order.executed.price
                self.buycomm = order.executed.comm
            else:  # Sell
                self.log('SELL EXECUTED, Price: {:.2f}, Cost: {:.2f}, Comm {:.2f}'.format(
                    order.executed.price,
                    order.executed.value,
                    order.executed.comm))

            self.bar_executed = len(self)

        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log('Order Canceled/Margin/Rejected')

        self.order = None

    def notify_trade(self, trade):
        if not trade.isclosed:
            return

        self.log('OPERATION PROFIT, GROSS %.2f, NET %.2f' %
                 (trade.pnl, trade.pnlcomm))

    def next(self):
        if not self.position:
            if self.close[0] > self.ketler.upper[0]:
                print(self.close[0])
                self.order = self.order_target_percent(target=0.99)
        else:
            if self.close[0] < self.ketler.lower[0]:
                print(self.close[0])
                self.order = self.sell()


if __name__ == '__main__':
    cerebro = bt.Cerebro()

    dataframe = pd.read_excel('数字板块信息.xlsx', index_col=0, parse_dates=True)
    dataframe['openinterest'] = 0
    data = bt.feeds.PandasData(dataname=dataframe,
                               fromdate=datetime.datetime(2022, 1, 4, 9, 35),
                               todate=datetime.datetime(2022, 1, 28, 15, 00))

    cerebro.adddata(data)

    cerebro.addstrategy(Strategy)
    cerebro.broker.setcash(1000000)
    cerebro.broker.setcommission(commission=0.003)
    cerebro.addsizer(bt.sizers.PercentSizer, percents=100)
    # cerebro.addsizer(bt.sizers.FixedSize, stake=100)

    cerebro.addanalyzer(btanalyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(btanalyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(btanalyzers.Returns, _name='returns')
    print('Starte Portfolio Value {}'.format(cerebro.broker.getvalue()))
    back = cerebro.run()
    print('end portfolio value {}'.format(cerebro.broker.getvalue()))

    par_list = [[x.analyzers.returns.get_analysis()['rtot'],
                 x.analyzers.returns.get_analysis()['rnorm100'],
                 x.analyzers.drawdown.get_analysis()['max']['drawdown'],
                 x.analyzers.sharpe.get_analysis()['sharperatio']
                 ] for x in back]
    par_df = pd.DataFrame(par_list, columns=['Total Return', 'APR', 'Drawdown', 'SharpRatio'])
    print(par_df)

    cerebro.plot(style='candle')



    # 现在减前几分钟有
    #现在减去前面的收盘价