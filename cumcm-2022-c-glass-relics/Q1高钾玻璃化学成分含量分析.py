import numpy as np
from time import time

import matplotlib.pyplot as plt
import pandas as pd

import seaborn as sns
from collections import Counter
import warnings
plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')


import pandas as pd
df = pd.read_excel('高钾玻璃数据.xlsx')
features = df.columns[:-1].tolist()
print(features)
print(df.shape)
print(df.head(5))
print(df.describe())#描述性统计
print(df['是否风化'].value_counts())#对类别进行描述



import pylab

pylab.rcParams['font.sans-serif'] = ['SimHei']
pylab.rcParams['font.sans-serif'] = ['Microsoft YaHei']
pylab.rcParams['axes.unicode_minus'] = False

wfh = df[df['是否风化'] == 0]
fh = df[df['是否风化']== 1]



for fea in features:
    plt.clf()  # 清图。
    plt.cla()  # 清坐标轴。
    plt.plot(wfh[fea], 'b-')
    plt.plot(fh[fea], 'r--')
    plt.legend([r"无风化", r"风化"], fontsize=18, edgecolor="black", loc='best', frameon=True)
    plt.ylabel('元素含量百分比')
    plt.title(fea+'风化前后对比', fontsize=18)
    plt.savefig('./高钾风化前后对比/'+fea+'.png')


