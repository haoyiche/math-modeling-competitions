import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
wfh = pd.read_excel('高钾玻璃数据.xlsx',sheet_name='Sheet3')
wfh = wfh.drop('是否风化',axis=1)

fh = pd.read_excel('高钾玻璃数据.xlsx',sheet_name='Sheet2')
print(wfh)
fh = fh.drop('是否风化',axis=1)

wfhavr = wfh.mean(axis = 0)
fhavr = fh.mean(axis=0)
print(wfhavr)
print(fhavr)
pred = wfhavr/fhavr * fh
print(pred)
# pred.to_excel('高钾预测风化前化学成分含量.xlsx')

wfh = pd.read_excel('铅钡玻璃数据.xlsx',sheet_name='Sheet3')
wfh = wfh.drop('是否风化',axis=1)

fh = pd.read_excel('铅钡玻璃数据.xlsx',sheet_name='Sheet2')
print(wfh)
fh = fh.drop('是否风化',axis=1)

wfhavr = wfh.mean(axis = 0)
fhavr = fh.mean(axis=0)
print(wfhavr)
print(fhavr)
pred = wfhavr/fhavr * fh
print(pred)

# pred.to_excel('铅钡预测风化前化学成分含量.xlsx'）

#作图

df = pd.read_excel('高钾预测风化前化学成分含量.xlsx')
print(df)
df2 = pd.read_excel('高钾已风化的化学成分含量.xlsx')
print(df2)

row = df['文物采样点'].tolist()
features = df.columns[1:].tolist()
# print(features)
for fea in features:
    plt.clf()  # 清图。
    plt.cla()  # 清坐标轴。
    plt.figure(figsize=(16, 14))
    plt.plot(row,df[fea], 'b-')
    plt.plot(row,df2[fea], 'r--')
    plt.legend([r"无风化", r"风化"], fontsize=18, edgecolor="black", loc='best', frameon=True)
    plt.ylabel('元素含量百分比')
    plt.title(fea+'预测风化前后对比', fontsize=18)
    plt.savefig('./预测高钾风化前后对比/'+fea+'.png')


df = pd.read_excel('铅钡预测风化前化学成分含量.xlsx')
print(df)
df2 = pd.read_excel('铅钡已风化的化学成分含量.xlsx')
print(df2)

row = df['文物采样点'].tolist()
features = df.columns[1:].tolist()
plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题

# print(features)
for fea in features:
    plt.clf()  # 清图。
    plt.cla()  # 清坐标轴。
    plt.figure(figsize=(16, 14))  # 设置大小
    plt.plot(row,df[fea], 'b-')
    plt.plot(row,df2[fea], 'r--')
    plt.legend([r"无风化", r"风化"], fontsize=18, edgecolor="black", loc='best', frameon=True)
    plt.ylabel('元素含量百分比')
    plt.title(fea+'预测风化前后对比', fontsize=18)
    plt.savefig('./预测铅钡风化前后对比/'+fea+'.png',bbox_inches='tight')