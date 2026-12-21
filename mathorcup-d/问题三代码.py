import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.cluster import OPTICS
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# df = pd.read_csv('附件1 弱覆盖栅格数据(筛选) - 副本.csv')
#
# df = df.drop(df[df['traffic']<=1].index) #删除x小于0.01或大于10的行
# X = df[['x','y']]
# print(df)
# print(X)
# # db = DBSCAN(eps=20, min_samples=10).fit(X)
# # db = OPTICS(max_eps=20,min_samples=1).fit(X)
# db = KMeans(n_clusters=5,init="k-means++",max_iter=1000).fit(X)
# labels = db.labels_
# df['cluster_db'] = labels  # 在数据集最后一列加上经过DBSCAN聚类后的结果
# print(df.sort_values('cluster_db'))
# print(df.groupby('cluster_db').mean())
# # df = df.drop(['traffic'],axis=1)
#
# df.to_csv("处理数据.csv")
df = pd.read_csv('处理数据.csv')

# df = df.drop(df[df['traffic']<=1].index) #删除x小于0.01或大于10的行
X = df[['x','y']]
# print(df)
# print(X)
# db = DBSCAN(eps=20, min_samples=10).fit(X)
# db = OPTICS(max_eps=20,min_samples=1).fit(X)
db = KMeans(n_clusters=15,init="k-means++",max_iter=1000).fit(X)
labels = db.labels_
df['cluster_db'] = labels  # 在数据集最后一列加上经过DBSCAN聚类后的结果
print(df.sort_values('cluster_db'))
print(df.groupby('cluster_db').mean())

# df = df.drop(['traffic'],axis=1)

# df.to_csv("处理数据.csv")


# cluster_1 = df[df['cluster_db'].isin([-1])]
cluster0 = df[df['cluster_db'].isin([0])]
cluster1 = df[df['cluster_db'].isin([1])]
cluster2 = df[df['cluster_db'].isin([2])]
cluster3 = df[df['cluster_db'].isin([3])]
cluster4 = df[df['cluster_db'].isin([4])]
cluster5 = df[df['cluster_db'].isin([5])]
cluster6 = df[df['cluster_db'].isin([6])]
cluster7 = df[df['cluster_db'].isin([7])]
cluster8 = df[df['cluster_db'].isin([8])]
cluster9 = df[df['cluster_db'].isin([9])]
cluster10 = df[df['cluster_db'].isin([10])]
cluster11 = df[df['cluster_db'].isin([11])]
cluster12 = df[df['cluster_db'].isin([12])]
cluster13 = df[df['cluster_db'].isin([13])]
cluster14 = df[df['cluster_db'].isin([14])]
cluster15 = df[df['cluster_db'].isin([15])]
fig,ax = plt.subplots(figsize = (12,8))
# ax.scatter(cluster_1['x'],cluster_1['y'],s = 10,c = (0, 0, 0.1, 0.1),marker='.')
ax.scatter(cluster0['x'],cluster0['y'],s = 10,c = (1, 0.1, 0, 0.8),marker='.')
ax.scatter(cluster1['x'],cluster1['y'],s = 10,c = (0.1, 1, 1, 0.7),marker='.')
ax.scatter(cluster2['x'],cluster2['y'],s = 10,c = (0.5, 1, 0.5, 0.7),marker='.')
ax.scatter(cluster3['x'],cluster3['y'],s = 10,c = (0.4, 0.1, 0.9, 0.6),marker='.')
ax.scatter(cluster4['x'],cluster4['y'],s = 10,c = (0.5, 0.2, 0,0.5),marker='.')
ax.scatter(cluster5['x'],cluster5['y'],s = 10,c = (0.6, 0.1, 1, 0.4),marker='.')
ax.scatter(cluster6['x'],cluster6['y'],s = 10,c = (0.7, 1, 0.1, 0.3),marker='.')
ax.scatter(cluster7['x'],cluster7['y'],s = 10,c = (0.8, 0.1, 1, 0.2),marker='.')
ax.scatter(cluster8['x'],cluster8['y'],s = 10,c = (0, 0.1, 1, 0.1),marker='.')
ax.scatter(cluster9['x'],cluster9['y'],s = 10,c = (0.1, 0.1, 1, 0.4),marker='.')
ax.scatter(cluster10['x'],cluster10['y'],s = 10,c = (0.1, 1, 1, 0.5),marker='.')
ax.scatter(cluster11['x'],cluster11['y'],s = 10,c = (0.1, 1, 0.1, 0.5),marker='.')
ax.scatter(cluster12['x'],cluster12['y'],s = 10,c = (0.1, 0.5, 0.1, 0.8),marker='.')
ax.scatter(cluster13['x'],cluster13['y'],s = 10,c = (0.1, 1, 0.9, 0.7),marker='.')
ax.scatter(cluster14['x'],cluster14['y'],s = 10,c = (0.0, 0.6, 0.1, 0.7),marker='.')
ax.scatter(cluster15['x'],cluster15['y'],s = 10,c = (1, 1, 0.1, 0.7),marker='.')
ax.legend()
plt.grid()
plt.show()


df1 = pd.read_excel("聚类区域一.xlsx")
plt.plot(df1["x"],df1["y"],'.')
X1 = df1[['x','y']]
# plt.show()
db1 = DBSCAN(eps=20, min_samples=10).fit(X1)
labels1 = db1.labels_
# print(labels1)
print(calinski_harabasz_score(X1, labels1))
df1['cluster_db'] = labels1  # 在数据集最后一列加上经过DBSCAN聚类后的结果
# print(df1.sort_values('cluster_db'))
# print(df1.groupby('cluster_db').mean())
# df1.to_csv("聚类结果yi.csv")
df1x = df1.groupby("cluster_db").mean()
# df1x.to_csv("区域一的各个样本中心点.csv")
# df1 = df1.drop(['traffic'],axis=1)
# cluster_1 = df1[df1['cluster_db'].isin([-1])]
cluster0 = df1[df1['cluster_db'].isin([0])]
# print(cluster1)
cluster1 = df1[df1['cluster_db'].isin([1])]
cluster2 = df1[df1['cluster_db'].isin([2])]
cluster3 = df1[df1['cluster_db'].isin([3])]
cluster4 = df1[df1['cluster_db'].isin([4])]
cluster5 = df1[df1['cluster_db'].isin([5])]
cluster6 = df1[df1['cluster_db'].isin([6])]
cluster7 = df1[df1['cluster_db'].isin([7])]
cluster8 = df1[df1['cluster_db'].isin([8])]
cluster9 = df1[df1['cluster_db'].isin([9])]
cluster10 = df1[df1['cluster_db'].isin([10])]
cluster11 = df1[df1['cluster_db'].isin([11])]
cluster12 = df1[df1['cluster_db'].isin([12])]
cluster13 = df1[df1['cluster_db'].isin([13])]
cluster14 = df1[df1['cluster_db'].isin([14])]
cluster15 = df1[df1['cluster_db'].isin([15])]
fig1,ax1 = plt.subplots(figsize = (12,8))
# ax1.scatter(cluster_1['x'],cluster_1['y'],s = 10,c = (0, 0, 0.1, 0.1),marker='.')
ax1.scatter(cluster0['x'],cluster0['y'],s = 10,c = (1, 0.1, 0, 0.8),marker='.')
ax1.scatter(cluster1['x'],cluster1['y'],s = 10,c = (0.1, 1, 1, 0.7),marker='.')
ax1.scatter(cluster2['x'],cluster2['y'],s = 10,c = (0.5, 1, 0.5, 0.7),marker='.')
ax1.scatter(cluster3['x'],cluster3['y'],s = 10,c = (0.4, 0.1, 0.9, 0.6),marker='.')
ax1.scatter(cluster4['x'],cluster4['y'],s = 10,c = (0.5, 0.2, 0,0.5),marker='.')
ax1.scatter(cluster5['x'],cluster5['y'],s = 10,c = (0.6, 0.1, 1, 0.4),marker='.')
ax1.scatter(cluster6['x'],cluster6['y'],s = 10,c = (0.7, 1, 0.1, 0.3),marker='.')
ax1.scatter(cluster7['x'],cluster7['y'],s = 10,c = (0.8, 0.1, 1, 0.2),marker='.')
ax1.scatter(cluster8['x'],cluster8['y'],s = 10,c = (0, 0.1, 1, 0.1),marker='.')
ax1.scatter(cluster9['x'],cluster9['y'],s = 10,c = (0.1, 0.1, 1, 0.4),marker='.')
ax1.scatter(cluster10['x'],cluster10['y'],s = 10,c = (0.1, 1, 1, 0.5),marker='.')
ax1.scatter(cluster11['x'],cluster11['y'],s = 10,c = (0.1, 1, 0.1, 0.5),marker='.')
ax1.scatter(cluster12['x'],cluster12['y'],s = 10,c = (0.1, 0.5, 0.1, 0.8),marker='.')
ax1.scatter(cluster13['x'],cluster13['y'],s = 10,c = (0.1, 1, 0.9, 0.7),marker='.')
ax1.scatter(cluster14['x'],cluster14['y'],s = 10,c = (0.0, 0.6, 0.1, 0.7),marker='.')
ax1.scatter(cluster15['x'],cluster15['y'],s = 10,c = (1, 1, 0.1, 0.7),marker='.')
plt.grid()
ax1.legend()
# plt.show()
#
#
df2 = pd.read_excel("聚类区域二.xlsx")
plt.plot(df2["x"],df2["y"],'.')
X2 = df2[['x','y']]
# plt.show()
db2 = DBSCAN(eps=20, min_samples=10).fit(X2)
labels2 = db2.labels_
df2['cluster_db'] = labels2  # 在数据集最后一列加上经过DBSCAN聚类后的结果
# print(df2.sort_values('cluster_db'))
# print(df2.groupby('cluster_db').mean())
print(calinski_harabasz_score(X2, labels2))
df2x = df2.groupby("cluster_db").mean()
# df2x.to_csv("区域二的各个样本中心点.csv")
# df2.to_csv("聚类结果二.csv")
# df2 = df2.drop(['traffic'],axis=1)
# cluster_1 = df2[df2['cluster_db'].isin([-1])]
cluster0 = df2[df2['cluster_db'].isin([0])]
cluster1 = df2[df2['cluster_db'].isin([1])]
cluster2 = df2[df2['cluster_db'].isin([2])]
cluster3 = df2[df2['cluster_db'].isin([3])]
cluster4 = df2[df2['cluster_db'].isin([4])]
cluster5 = df2[df2['cluster_db'].isin([5])]
cluster6 = df2[df2['cluster_db'].isin([6])]
cluster7 = df2[df2['cluster_db'].isin([7])]
cluster8 = df2[df2['cluster_db'].isin([8])]
cluster9 = df2[df2['cluster_db'].isin([9])]
cluster10 = df2[df2['cluster_db'].isin([10])]
cluster11 = df2[df2['cluster_db'].isin([11])]
cluster12 = df2[df2['cluster_db'].isin([12])]
cluster13 = df2[df2['cluster_db'].isin([13])]
cluster14 = df2[df2['cluster_db'].isin([14])]
cluster15 = df2[df2['cluster_db'].isin([15])]
fig2,ax2 = plt.subplots(figsize = (12,8))
# ax2.scatter(cluster_1['x'],cluster_1['y'],s = 10,c = (0, 0, 0.1, 0.1),marker='.')
ax2.scatter(cluster0['x'],cluster0['y'],s = 10,c = (1, 0.1, 0, 0.8),marker='.')
ax2.scatter(cluster1['x'],cluster1['y'],s = 10,c = (0.1, 1, 1, 0.7),marker='.')
ax2.scatter(cluster2['x'],cluster2['y'],s = 10,c = (0.5, 1, 0.5, 0.7),marker='.')
ax2.scatter(cluster3['x'],cluster3['y'],s = 10,c = (0.4, 0.1, 0.9, 0.6),marker='.')
ax2.scatter(cluster4['x'],cluster4['y'],s = 10,c = (0.5, 0.2, 0,0.5),marker='.')
ax2.scatter(cluster5['x'],cluster5['y'],s = 10,c = (0.6, 0.1, 1, 0.4),marker='.')
ax2.scatter(cluster6['x'],cluster6['y'],s = 10,c = (0.7, 1, 0.1, 0.3),marker='.')
ax2.scatter(cluster7['x'],cluster7['y'],s = 10,c = (0.8, 0.1, 1, 0.2),marker='.')
ax2.scatter(cluster8['x'],cluster8['y'],s = 10,c = (0, 0.1, 1, 0.1),marker='.')
ax2.scatter(cluster9['x'],cluster9['y'],s = 10,c = (0.1, 0.1, 1, 0.4),marker='.')
ax2.scatter(cluster10['x'],cluster10['y'],s = 10,c = (0.1, 1, 1, 0.5),marker='.')
ax2.scatter(cluster11['x'],cluster11['y'],s = 10,c = (0.1, 1, 0.1, 0.5),marker='.')
ax2.scatter(cluster12['x'],cluster12['y'],s = 10,c = (0.1, 0.5, 0.1, 0.8),marker='.')
ax2.scatter(cluster13['x'],cluster13['y'],s = 10,c = (0.1, 1, 0.9, 0.7),marker='.')
ax2.scatter(cluster14['x'],cluster14['y'],s = 10,c = (0.0, 0.6, 0.1, 0.7),marker='.')
ax2.scatter(cluster15['x'],cluster15['y'],s = 10,c = (1, 1, 0.1, 0.7),marker='.')
plt.grid()
ax1.legend()
# plt.show()


df3 = pd.read_excel("聚类区域三.xlsx")
plt.plot(df3["x"],df3["y"],'.')
X3 = df3[['x','y']]
# plt.show()
db3 = DBSCAN(eps=20, min_samples=10).fit(X3)
labels3 = db3.labels_
df3['cluster_db'] = labels3  # 在数据集最后一列加上经过DBSCAN聚类后的结果
# print(df3.sort_values('cluster_db'))
# print(df3.groupby('cluster_db').mean())
print(calinski_harabasz_score(X3, labels3))

df3x = df3.groupby("cluster_db").mean()
# df3x.to_csv("区域三的各个样本中心点.csv")
# df3.to_csv("聚类结果三.csv")
# df3 = df3.drop(['traffic'],axis=1)
# cluster_1 = df1[df1['cluster_db'].isin([-1])]
cluster0 = df3[df3['cluster_db'].isin([0])]
cluster1 = df3[df3['cluster_db'].isin([1])]
cluster2 = df3[df3['cluster_db'].isin([2])]
cluster3 = df3[df3['cluster_db'].isin([3])]
cluster4 = df3[df3['cluster_db'].isin([4])]
cluster5 = df3[df3['cluster_db'].isin([5])]
cluster6 = df3[df3['cluster_db'].isin([6])]
cluster7 = df3[df3['cluster_db'].isin([7])]
cluster8 = df3[df3['cluster_db'].isin([8])]
cluster9 = df3[df3['cluster_db'].isin([9])]
cluster10 = df3[df3['cluster_db'].isin([10])]
cluster11 = df3[df3['cluster_db'].isin([11])]
cluster12 = df3[df3['cluster_db'].isin([12])]
cluster13 = df3[df3['cluster_db'].isin([13])]
cluster14 = df3[df3['cluster_db'].isin([14])]
cluster15 = df3[df3['cluster_db'].isin([15])]
fig3,ax3 = plt.subplots(figsize = (12,8))
# ax2.scatter(cluster_1['x'],cluster_1['y'],s = 10,c = (0, 0, 0.1, 0.1),marker='.')
ax3.scatter(cluster0['x'],cluster0['y'],s = 10,c = (1, 0.1, 0, 0.8),marker='.')
ax3.scatter(cluster1['x'],cluster1['y'],s = 10,c = (0.1, 1, 1, 0.7),marker='.')
ax3.scatter(cluster2['x'],cluster2['y'],s = 10,c = (0.5, 1, 0.5, 0.7),marker='.')
ax3.scatter(cluster3['x'],cluster3['y'],s = 10,c = (0.4, 0.1, 0.9, 0.6),marker='.')
ax3.scatter(cluster4['x'],cluster4['y'],s = 10,c = (0.5, 0.2, 0,0.5),marker='.')
ax3.scatter(cluster5['x'],cluster5['y'],s = 10,c = (0.6, 0.1, 1, 0.4),marker='.')
ax3.scatter(cluster6['x'],cluster6['y'],s = 10,c = (0.7, 1, 0.1, 0.3),marker='.')
ax3.scatter(cluster7['x'],cluster7['y'],s = 10,c = (0.8, 0.1, 1, 0.2),marker='.')
ax3.scatter(cluster8['x'],cluster8['y'],s = 10,c = (0, 0.1, 1, 0.1),marker='.')
ax3.scatter(cluster9['x'],cluster9['y'],s = 10,c = (0.1, 0.1, 1, 0.4),marker='.')
ax3.scatter(cluster10['x'],cluster10['y'],s = 10,c = (0.1, 1, 1, 0.5),marker='.')
ax3.scatter(cluster11['x'],cluster11['y'],s = 10,c = (0.1, 1, 0.1, 0.5),marker='.')
ax3.scatter(cluster12['x'],cluster12['y'],s = 10,c = (0.1, 0.5, 0.1, 0.8),marker='.')
ax3.scatter(cluster13['x'],cluster13['y'],s = 10,c = (0.1, 1, 0.9, 0.7),marker='.')
ax3.scatter(cluster14['x'],cluster14['y'],s = 10,c = (0.0, 0.6, 0.1, 0.7),marker='.')
ax3.scatter(cluster15['x'],cluster15['y'],s = 10,c = (1, 1, 0.1, 0.7),marker='.')
plt.grid()
ax1.legend()
# plt.show()




df4 = pd.read_excel("聚类区域四.xlsx")
plt.plot(df4["x"],df4["y"],'.')
X4 = df4[['x','y']]
# plt.show()
db4 = DBSCAN(eps=20, min_samples=10).fit(X4)
labels4 = db4.labels_
df4['cluster_db'] = labels4  # 在数据集最后一列加上经过DBSCAN聚类后的结果
print(calinski_harabasz_score(X4, labels4))
# print(df4.sort_values('cluster_db'))
# print(df4.groupby('cluster_db').mean())
# df4x = df4.groupby("cluster_db").mean()
# df4x.to_csv("区域四的各个样本中心点.csv")
# df4.to_csv("聚类结果四.csv")
# df4 = df4.drop(['traffic'],axis=1)
# cluster_1 = df4[df4['cluster_db'].isin([-1])]
cluster0 = df4[df4['cluster_db'].isin([0])]
cluster1 = df4[df4['cluster_db'].isin([1])]
cluster2 = df4[df4['cluster_db'].isin([2])]
cluster3 = df4[df4['cluster_db'].isin([3])]
cluster4 = df4[df4['cluster_db'].isin([4])]
cluster5 = df4[df4['cluster_db'].isin([5])]
cluster6 = df4[df4['cluster_db'].isin([6])]
cluster7 = df4[df4['cluster_db'].isin([7])]
cluster8 = df4[df4['cluster_db'].isin([8])]
cluster9 = df4[df4['cluster_db'].isin([9])]
cluster10 = df4[df4['cluster_db'].isin([10])]
cluster11 = df4[df4['cluster_db'].isin([11])]
cluster12 = df4[df4['cluster_db'].isin([12])]
cluster13 = df4[df4['cluster_db'].isin([13])]
cluster14 = df4[df4['cluster_db'].isin([14])]
cluster15 = df4[df4['cluster_db'].isin([15])]
fig4,ax4 = plt.subplots(figsize = (12,8))
# ax4.scatter(cluster_1['x'],cluster_1['y'],s = 10,c = (0, 0, 0.1, 0.1),marker='.')
ax4.scatter(cluster0['x'],cluster0['y'],s = 10,c = (1, 0.1, 0, 0.8),marker='.')
ax4.scatter(cluster1['x'],cluster1['y'],s = 10,c = (0.1, 1, 1, 0.7),marker='.')
ax4.scatter(cluster2['x'],cluster2['y'],s = 10,c = (0.5, 1, 0.5, 0.7),marker='.')
ax4.scatter(cluster3['x'],cluster3['y'],s = 10,c = (0.4, 0.1, 0.9, 0.6),marker='.')
ax4.scatter(cluster4['x'],cluster4['y'],s = 10,c = (0.5, 0.2, 0,0.5),marker='.')
ax4.scatter(cluster5['x'],cluster5['y'],s = 10,c = (0.6, 0.1, 1, 0.4),marker='.')
ax4.scatter(cluster6['x'],cluster6['y'],s = 10,c = (0.7, 1, 0.1, 0.3),marker='.')
ax4.scatter(cluster7['x'],cluster7['y'],s = 10,c = (0.8, 0.1, 1, 0.2),marker='.')
ax4.scatter(cluster8['x'],cluster8['y'],s = 10,c = (0, 0.1, 1, 0.1),marker='.')
ax4.scatter(cluster9['x'],cluster9['y'],s = 10,c = (0.1, 0.1, 1, 0.4),marker='.')
ax4.scatter(cluster10['x'],cluster10['y'],s = 10,c = (0.1, 1, 1, 0.5),marker='.')
ax4.scatter(cluster11['x'],cluster11['y'],s = 10,c = (0.1, 1, 0.1, 0.5),marker='.')
ax4.scatter(cluster12['x'],cluster12['y'],s = 10,c = (0.1, 0.5, 0.1, 0.8),marker='.')
ax4.scatter(cluster13['x'],cluster13['y'],s = 10,c = (0.1, 1, 0.9, 0.7),marker='.')
ax4.scatter(cluster14['x'],cluster14['y'],s = 10,c = (0.0, 0.6, 0.1, 0.7),marker='.')
ax4.scatter(cluster15['x'],cluster15['y'],s = 10,c = (1, 1, 0.1, 0.7),marker='.')
plt.grid()
ax1.legend()
# plt.show()



df5 = pd.read_excel("聚类区域五.xlsx")
plt.plot(df5["x"],df5["y"],'.')
X5 = df5[['x','y']]
# plt.show()
db5 = DBSCAN(eps=20, min_samples=10).fit(X5)
labels5 = db5.labels_
df5['cluster_db'] = labels5  # 在数据集最后一列加上经过DBSCAN聚类后的结果
print(calinski_harabasz_score(X5, labels5))
# print(df5.sort_values('cluster_db'))
# print(df5.groupby('cluster_db').mean())
# df5x = df5.groupby("cluster_db").mean()
# df5x.to_csv("区域五的各个样本中心点.csv")
# df5 = df5.drop(['traffic'],axis=1)
# df5.to_csv("聚类结果五.csv")
# cluster_1 = df5[df5['cluster_db'].isin([-1])]
cluster0 = df5[df5['cluster_db'].isin([0])]
cluster1 = df5[df5['cluster_db'].isin([1])]
cluster2 = df5[df5['cluster_db'].isin([2])]
cluster3 = df5[df5['cluster_db'].isin([3])]
cluster4 = df5[df5['cluster_db'].isin([4])]
cluster5 = df5[df5['cluster_db'].isin([5])]
cluster6 = df5[df5['cluster_db'].isin([6])]
cluster7 = df5[df5['cluster_db'].isin([7])]
cluster8 = df5[df5['cluster_db'].isin([8])]
cluster9 = df5[df5['cluster_db'].isin([9])]
cluster10 = df5[df5['cluster_db'].isin([10])]
cluster11 = df5[df5['cluster_db'].isin([11])]
cluster12 = df5[df5['cluster_db'].isin([12])]
cluster13 = df5[df5['cluster_db'].isin([13])]
cluster14 = df5[df5['cluster_db'].isin([14])]
cluster15 = df5[df5['cluster_db'].isin([15])]
fig5,ax5 = plt.subplots(figsize = (12,8))
# ax5.scatter(cluster_1['x'],cluster_1['y'],s = 10,c = (0, 0, 0.1, 0.1),marker='.')
ax5.scatter(cluster0['x'],cluster0['y'],s = 10,c = (1, 0.1, 0, 0.8),marker='.')
ax5.scatter(cluster1['x'],cluster1['y'],s = 10,c = (0.1, 1, 1, 0.7),marker='.')
ax5.scatter(cluster2['x'],cluster2['y'],s = 10,c = (0.5, 1, 0.5, 0.7),marker='.')
ax5.scatter(cluster3['x'],cluster3['y'],s = 10,c = (0.4, 0.1, 0.9, 0.6),marker='.')
ax5.scatter(cluster4['x'],cluster4['y'],s = 10,c = (0.5, 0.2, 0,0.5),marker='.')
ax5.scatter(cluster5['x'],cluster5['y'],s = 10,c = (0.6, 0.1, 1, 0.4),marker='.')
ax5.scatter(cluster6['x'],cluster6['y'],s = 10,c = (0.7, 1, 0.1, 0.3),marker='.')
ax5.scatter(cluster7['x'],cluster7['y'],s = 10,c = (0.8, 0.1, 1, 0.2),marker='.')
ax5.scatter(cluster8['x'],cluster8['y'],s = 10,c = (0, 0.1, 1, 0.1),marker='.')
ax5.scatter(cluster9['x'],cluster9['y'],s = 10,c = (0.1, 0.1, 1, 0.4),marker='.')
ax5.scatter(cluster10['x'],cluster10['y'],s = 10,c = (0.1, 1, 1, 0.5),marker='.')
ax5.scatter(cluster11['x'],cluster11['y'],s = 10,c = (0.1, 1, 0.1, 0.5),marker='.')
ax5.scatter(cluster12['x'],cluster12['y'],s = 10,c = (0.1, 0.5, 0.1, 0.8),marker='.')
ax5.scatter(cluster13['x'],cluster13['y'],s = 10,c = (0.1, 1, 0.9, 0.7),marker='.')
ax5.scatter(cluster14['x'],cluster14['y'],s = 10,c = (0.0, 0.6, 0.1, 0.7),marker='.')
ax5.scatter(cluster15['x'],cluster15['y'],s = 10,c = (1, 1, 0.1, 0.7),marker='.')
plt.grid()
# ax1.legend()
# plt.show()
