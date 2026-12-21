import numpy as np
import tushare as ts
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import backtrader as bt
df = pd.read_excel('数字板块信息.xlsx')
print(df['时间'])
# df['openinterest'] = 0
# data = bt.feeds.PandasData(dataname=df,
#                            fromdate=df.datetime(2022, 1, 5, 9, 35),
#                            todate=df.datetime(2022, 1, 5, 15, 00))

df['时间'] = pd.to_datetime(df['时间'])  # 转换日期列的格式，便于作图
df.set_index(['时间'], inplace=True)  # 将日期列作为行索引
df = df.sort_index()  # 倒序，因为Tushare的数据是最近的交易日数据显示在DataFrame上方，倒序后方能保证作图时X轴从左到右时间序列递增。


PABank =df.close['2022']
PABank.describe()


lag5PABank = PABank.shift(5)
# 求5日动量
momentum5 = PABank - lag5PABank
# 绘制收盘价时序图与动量曲线图
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.subplot(211)
plt.plot(PABank,'b*')
plt.xlabel('date')
plt.ylabel('Close')
plt.title('平安银行2020年收盘价时序图&5日动量图')

plt.subplot(212)
plt.plot(momentum5,'r-*')
plt.xlabel('date')
plt.ylabel('momentum5')
plt.show()

Momen5 = PABank/lag5PABank -1
Momen5 = Momen5.dropna()
# 然后基本同上：
# 绘制收盘价时序图与动量曲线图
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.subplot(211)
plt.plot(PABank,'b*')
plt.xlabel('date')
plt.ylabel('Close')
plt.title('平安银行2020年收盘价时序图&5日动量图(作除法)')

plt.subplot(212)
plt.plot(Momen5,'r-*')
plt.xlabel('date')
plt.ylabel('momentum5')
plt.show()


# 定义求动量的函数
def momentum(price, period):
    lagPrice = price.shift(period)
    momen = price - lagPrice
    momen = momen.dropna()
    return momen


# 定义求动量且绘时序图及动量图的函数
def momentum_plot(price, period):
    import matplotlib.pyplot as plt
    lagPrice = price.shift(period)
    momen = price - lagPrice
    momen = momen.dropna()

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.subplot(211)
    plt.plot(price, 'b*')
    plt.xlabel('date')
    plt.ylabel('Close')
    plt.grid(True)
    plt.title('收盘价时序图(上)&{}日动量图(下)'.format(period))

    plt.subplot(212)
    plt.grid(True)
    plt.plot(momen, 'r-*')
    plt.xlabel('date')
    plt.ylabel('Momentum')
    plt.show()

momentum_plot(PABank,10)


def candel_momen_plot(df, period):
    import matplotlib.pyplot as plt
    import mplfinance as mpf
    price = df.close
    lagPrice = price.shift(period)
    momen = price - lagPrice
    momen = momen.dropna()
    df1 = df.loc[momen.index[0]:, :]  # 使K线图起始时间与动量图相同
    s = mpf.make_mpf_style(base_mpf_style='nightclouds', rc={'font.family': 'SimHei', 'axes.unicode_minus': 'False'})
    add_plot = [mpf.make_addplot(momen)]
    mpf.plot(df1, type='candle', style=s, title='K线图与动量图', addplot=add_plot, volume=True)

# 调用
candel_momen_plot(df['2022'],5)
# 这次我们提取平安银行从2019年到昨天(2021-04-26)的收盘数据
Close = df['2022'].close
momen35 = momentum(Close,35)    # 使用前边定义过的函数
signal = []   # 交易信号空列表
#  动量值为负表示卖出
# 动量值为正表示买入
for i in momen35:
	if i > 0:
		signal.append(1)
	else:
		signal.append(-1)

signal = pd.Series(signal, index=momen35.index)

# 根据买卖点，指定买入和卖出交易，并计算收益率
tradeSig = signal.shift(1)    # 滞后一天交易
ret = Close/Close.shift(1)-1    # 计算收益率
print(ret)
Mom35Ret = (ret*tradeSig).dropna()  # 去空值
# 策略评价
# 计算胜率
win=Mom35Ret[Mom35Ret>0]
winrate = len(win)/len(Mom35Ret != 0)
print(winrate)


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.subplot(211)
plt.plot(ret[-len(Mom35Ret):],'b')
plt.ylabel('return')
plt.title('收益率时序图')
plt.subplot(212)
plt.plot(Mom35Ret,'r')
plt.ylabel('Mom35Ret')
plt.title('动量交易策略收益率时序图')
plt.show()
loss = -Mom35Ret[Mom35Ret < 0]

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.subplot(211)
win.hist()
plt.title("盈利直方图")

plt.subplot(212)
loss.hist()
plt.title("损失直方图")


performance = pd.DataFrame({"win":win.describe(),"loss":loss.describe()})
