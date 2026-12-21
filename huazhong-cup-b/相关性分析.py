import pandas as pd

import numpy as np

from matplotlib import pyplot as plt
import seaborn as sns
sns.set()

#对利用pca融合后的数据采用斯皮尔曼相关系数进行相关性分析
data = pd.read_excel("arrg_pca.xlsx")
print(data)
#归一化
from sklearn.preprocessing import MinMaxScaler
mms = MinMaxScaler()
dataX = mms.fit_transform(data)
print(dataX)

dataX  = pd.DataFrame(dataX)
dataX.to_excel('arrg_pca.xlsx')


print(data.corr('spearman'))

dataX = data.corr('spearman')
dataX = pd.DataFrame(dataX)
# dataX.to_excel('相关性表格.xlsx')


plt.rcParams['font.sans-serif']=['SimHei']
fig = plt.figure(figsize=(10,10))
sns.heatmap(dataX,annot = True,linewidths=1)
plt.show()

print(dataX['数字经济信息'])
data = dataX['数字经济信息']
data.to_excel('数字经济信息相关性.xlsx')


#对成交量与其他指标采用斯皮尔曼相关系数进行相关性分许
data = pd.read_excel("成交量pca.xlsx")
print(data)

# from sklearn.preprocessing import MinMaxScaler
# mms = MinMaxScaler()
# dataX = mms.fit_transform(data)
# print(dataX)
#
# dataX  = pd.DataFrame(dataX)
# dataX.to_excel('arrg_pca.xlsx')


print(data.corr('spearman'))

dataX = data.corr('spearman')
dataX = pd.DataFrame(dataX)
# dataX.to_excel('成交量相关性表格.xlsx')


plt.rcParams['font.sans-serif']=['SimHei']
fig = plt.figure(figsize=(10,10))
sns.heatmap(dataX,annot = True,linewidths=1)
plt.show()

print(dataX['成交量'])
data = dataX['成交量']
# data.to_excel('成交量信息相关性.xlsx')

#对收盘价与其他指标采用斯皮尔曼相关系数进行相关性分析
data = pd.read_excel("收盘价相关性分析.xlsx")
print(data)

from sklearn.preprocessing import MinMaxScaler
mms = MinMaxScaler()
dataX = mms.fit_transform(data)
print(dataX)

dataX  = pd.DataFrame(dataX)
dataX.to_excel('arrg_pca.xlsx')


print(data.corr('spearman'))

dataX = data.corr('spearman')
dataX = pd.DataFrame(dataX)
dataX.to_excel('收盘价相关性表格.xlsx')


plt.rcParams['font.sans-serif']=['SimHei']
fig = plt.figure(figsize=(10,10))
sns.heatmap(dataX,annot = True,linewidths=1)
plt.show()

print(dataX['收盘价'])
data = dataX['收盘价']
data.to_excel('收盘价格信息相关性.xlsx')