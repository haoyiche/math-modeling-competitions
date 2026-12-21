import pandas as pd
import numpy as np

df = pd.read_excel("arrg.xlsx")
print(df)
#进行六个指标归一化处理
# dfx = df.drop(['日期'],axis = 1)
# print(dfx)
# from sklearn.preprocessing import MinMaxScaler
# mms = MinMaxScaler()
# dataX = mms.fit_transform(df)
# # print(dataX)
# dataX = pd.DataFrame(dataX)
# print(dataX)
# dataX.to_excel("六指标归一化.xlsx")
#
#


# data = pd.read_excel('数字板块信息.xlsx')
# print(data)
# df = data.drop(['时间'],axis = 1)
# print(df)
#
#进行主成分分析
from sklearn.preprocessing import MinMaxScaler
mms = MinMaxScaler()
dataX = mms.fit_transform(df)

from sklearn.decomposition import PCA
from sklearn import preprocessing
pca = PCA(n_components=1,whiten=True)
data=pca.fit_transform(dataX)
# print(data)
print(pca.components_)
print(pca.explained_variance_)
print(pca.explained_variance_ratio_)
print(pca.get_covariance())
print()

data = pd.DataFrame(data)
# # data.to_excel("pca_数据.xlsx")