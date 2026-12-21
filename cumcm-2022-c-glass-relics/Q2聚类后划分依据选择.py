import matplotlib.pyplot as plt
import numpy as np
import random

from sklearn.neighbors import KDTree

import pandas as pd
df = pd.read_excel('qianbei.xlsx')
df2 = pd.read_excel('qianbei1.xlsx')
features = df2.columns[1:].tolist()
print(features)
# print(df)
X_train = df.drop(['聚类结果'],axis=1)
y_train = df['聚类结果']
# print(X_train)
X_train = X_train

# 计算fisher得分
items = list(range(0,9))

num_classes = len(set(y_train))

fisher_score = []

grouped = df.groupby(['聚类结果'], as_index=False)
print(grouped)
n = [len(X_train[y_train == k]) for k in range(num_classes)]
print(n)
print(items,'1112')
print(X_train)
print(num_classes)
for i in items:  # 遍历所有特征列
    temp = grouped[i].agg({str(i)+'_mean': 'mean',
                           str(i)+'_std': 'std'})     # 已求出特征i在各类别k中的均值u_ik、方差p_ik

    numerator = 0
    denominator = 0

    u_i = X_train[i].mean()

    for k in range(num_classes):
        n_k = n[k]
        u_ik = temp.iloc[k, :][str(i)+'_mean']
        p_ik = temp.iloc[k, :][str(i)+'_std']

        numerator += n_k*(u_ik-u_i)**2
        denominator += n_k*p_ik**2

    fisher_score.append(numerator/denominator)
print(fisher_score)
plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题
plt.grid()
plt.title('fisher score得分',fontsize = 18)
for a,b in zip(features,fisher_score):   #柱子上的数字显示
 plt.text(a,b,'%.4f'%b,ha='center',va='bottom',fontsize=18);
plt.bar(features,fisher_score,facecolor='#9999ff',edgecolor='white')
plt.show()


import pandas as pd
df = pd.read_excel('高钾聚类结果.xlsx')
df2 = pd.read_excel('gaojia1.xlsx')
features = df2.columns[1:].tolist()
print(features)
# print(df)
X_train = df.drop(['聚类结果'],axis=1)
y_train = df['聚类结果']
# print(X_train)
X_train = X_train

# 计算fisher得分
items = list(range(0,9))

num_classes = len(set(y_train))

fisher_score = []

grouped = df.groupby(['聚类结果'], as_index=False)
print(grouped)
n = [len(X_train[y_train == k]) for k in range(num_classes)]
print(n)
print(items,'1112')
print(X_train)
print(num_classes)
for i in items:  # 遍历所有特征列
    temp = grouped[i].agg({str(i)+'_mean': 'mean',
                           str(i)+'_std': 'std'})     # 已求出特征i在各类别k中的均值u_ik、方差p_ik

    numerator = 0
    denominator = 0

    u_i = X_train[i].mean()

    for k in range(num_classes):
        n_k = n[k]
        u_ik = temp.iloc[k, :][str(i)+'_mean']
        p_ik = temp.iloc[k, :][str(i)+'_std']

        numerator += n_k*(u_ik-u_i)**2
        denominator += n_k*p_ik**2

    fisher_score.append(numerator/denominator)
print(fisher_score)
plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题
plt.grid()
plt.title('fisher score得分',fontsize = 18)
for a,b in zip(features,fisher_score):   #柱子上的数字显示
 plt.text(a,b,'%.4f'%b,ha='center',va='bottom',fontsize=18);
plt.bar(features,fisher_score,facecolor='#9999ff',edgecolor='white')
plt.show()