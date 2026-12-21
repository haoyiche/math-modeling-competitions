import pandas as pd
import numpy as np








buy_price = [1549.568,1506.66,1478.427,1437.39,1448.592,1442.535,1445.815,1435.676,1461.840,1493.539,1476.994,1476.174,1456.959,1455.638,1450.675,1426.261,1381.158]#选取的买入值
sell_price = [1560.91,1506.83,1488.775,1480.61,1462.775,1453.804,1448.244,1446.550,1480.069,1511.798,1481.811,1484.128,1456.352,1464.306,1454.336,1440.486,1387.979]#选取的出售值
days_profit = []#日利润
all_profit = 0#总利润
value = 1000000.0#总资产
value_days = []#日资产
max_size = 0#每次买卖的最大最大股数
all_size = []#每天股数列表
other_price = 0#其他金额，买入股票剩余资金
# print(len(buy_price))
# print(len(sell_price))

#计算当日利润，当日总资产，当日交易股数，总利润
for i in range(len(buy_price)):
     max_size= value//(buy_price[i]*1.003)
     other_price = value - max_size * buy_price[i] *1.003
     all_size.append(max_size)
     value = max_size*sell_price[i]*0.997#卖出之后的收入
     value_days.append(value)
     days_profit.append(value - max_size * buy_price[i] *1.003)#当天利润
     value = value + other_price
     all_profit += days_profit[i]
# print(days_profit)
# print(value_days)
# print(all_size)
# print(all_profit)

value_days.insert(0,1000000)
# print(value_days)
# print(len(value_days))
pro_fit_rate = 1
days_profit_rate = []
#计算总利润率和当当日利润率
for i in range(len(value_days)-1):
     pro_fit_rate *= 1+(value_days[i+1]-value_days[i])/value_days[i]
     days_profit_rate.append((value_days[i+1]-value_days[i])/value_days[i])
# print(pro_fit_rate-1)
days_profit_rate.insert(-1,0)
days_profit_rate.insert(5,0)
print(days_profit_rate)
#
# print(len(days_profit_rate))


#中证500指数
zhong_500 = [7359.40,7354.46,7222.67,7229.96,7175.68,7191.45,7135.22,7196.93,7097.76,7081.14,7157.86,7163.16,7118.776,7056.79,6976.62,6979.25,6743.96,6782.58,6605.92,6580.53]
zhong_500_rate = []
# print(len(zhong_500))
#计算中证500指数比率
for i in range(len(zhong_500)-1):
     zhong_500_rate.append((zhong_500[i + 1] - zhong_500[i]) / zhong_500[i])

# print(zhong_500_rate)

#计算超额收益率和日均超额收益率
chao_rate = []
days_arrg = 0
for i in range(len(days_profit_rate)):
     chao_rate.append(days_profit_rate[i] - zhong_500_rate[i]*0.9)

days_arrg = sum(chao_rate)/19
# print(days_arrg)
chao_rate = np.array(chao_rate)
chao_rate_std = np.std(chao_rate)
# print(chao_rate)
# 计算信息比率
xinxi_rate = days_arrg/chao_rate_std
# print(xinxi_rate)

#计算最大回撤率
value_days = np.array(value_days)
max_return = (np.max(value_days)-np.min(value_days[np.argmax(value_days):]))/np.max(value_days)
# print(max_return)

days_profit = np.array(days_profit)
value_days = np.array(value_days)
all_size = np.array(all_size)
days_profit_rate = np.array(days_profit_rate)
zhong_500_rate = np.array(zhong_500_rate)
days_arrg = np.array(days_arrg)
chao_rate = np.array(chao_rate)



print(days_profit)
print(value_days)
print(all_size)
print(all_profit)
print(days_profit_rate)
print(zhong_500_rate)
print(days_arrg)
print(chao_rate)
print(xinxi_rate)
print(max_return)