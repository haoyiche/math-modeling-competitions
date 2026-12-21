#Word2vec词向量构造
import pandas as pd
from gensim.models import Word2Vec
import numpy as np


df = pd.read_excel('表单一.xlsx')

x_all = df
x_ = np.asarray(df['颜色'])
x_all_zhenduan = []
print(x_)
for item in x_:
    x_all_zhenduan.append([item])
model = Word2Vec(x_all_zhenduan, workers=4, min_count=1,vector_size = 16)#进行词向量构造
model.wv.save_word2vec_format("word2vec_modelys.bin",binary=True)
print(model.wv.index_to_key)
get_ci = {}
for item in model.wv.index_to_key:
    get_ci[item] = list(model.wv[item])
#
x_all['颜色'] = x_all['颜色'].apply(lambda x:get_ci[x] if x in get_ci else None)
x_all['颜色'].to_csv("ys.csv",index=False)

df1 = pd.read_csv('ys.csv')
# print(df1)

#进行pca处理
b = np.asarray(df1)
#读取构造后的词向量
temp = []
for i in range(b.shape[0]):
    x_ = np.asarray([float(x) for x in b[i][0][1:-1].split(',')]).astype(float)
    temp.append(x_)
#
temp = np.asarray(temp)
print(temp.shape)
print(temp)
#使用PCA对词向量进行降维，得到强词向量
from sklearn.decomposition import PCA
pca1 = PCA(n_components=1)
data = pca1.fit_transform(temp)
print(data)
print("data的贡献率：{}".format(pca1.explained_variance_ratio_))
data = pd.DataFrame(data)
data.to_excel('降维后的词向量.xlsx')


#分别对颜色纹饰和类型进行词向量化处理
df = pd.read_excel('表单一.xlsx')

x_all = df
x_ = np.asarray(df['类型'])
x_all_zhenduan = []
print(x_)
for item in x_:
    x_all_zhenduan.append([item])
model = Word2Vec(x_all_zhenduan, workers=4, min_count=1,vector_size = 2)
model.wv.save_word2vec_format("word2vec_modelys.bin",binary=True)
print(model.wv.index_to_key)
get_ci = {}
for item in model.wv.index_to_key:
    get_ci[item] = list(model.wv[item])
#
x_all['类型'] = x_all['类型'].apply(lambda x:get_ci[x] if x in get_ci else None)
x_all['类型'].to_csv("lx.csv",index=False)

df1 = pd.read_csv('lx.csv')
print(df1)
#进行pca处理
b = np.asarray(df1)

temp = []
for i in range(b.shape[0]):
    x_ = np.asarray([float(x) for x in b[i][0][1:-1].split(',')]).astype(float)
    temp.append(x_)

temp = np.asarray(temp)
print(temp.shape)
print(temp)
from sklearn.decomposition import PCA
pca1 = PCA(n_components=1)
data = pca1.fit_transform(temp)
print(data)
print("data的贡献率：{}".format(pca1.explained_variance_ratio_))
data = pd.DataFrame(data)
data.to_excel('降维后的词向量（类型）.xlsx')
#
df = pd.read_excel('表单一.xlsx')

x_all = df
x_ = np.asarray(df['纹饰'])
x_all_zhenduan = []
print(x_)
for item in x_:
    x_all_zhenduan.append([item])
model = Word2Vec(x_all_zhenduan, workers=4, min_count=1,vector_size = 3)
model.wv.save_word2vec_format("word2vec_modelys.bin",binary=True)
print(model.wv.index_to_key)
get_ci = {}
for item in model.wv.index_to_key:
    get_ci[item] = list(model.wv[item])
#
x_all['纹饰'] = x_all['纹饰'].apply(lambda x:get_ci[x] if x in get_ci else None)
x_all['纹饰'].to_csv("ws.csv",index=False)

df1 = pd.read_csv('ws.csv')
print(df1)
#进行pca处理
b = np.asarray(df1)

temp = []
for i in range(b.shape[0]):
    x_ = np.asarray([float(x) for x in b[i][0][1:-1].split(',')]).astype(float)
    temp.append(x_)

temp = np.asarray(temp)
print(temp.shape)
print(temp)
from sklearn.decomposition import PCA
pca1 = PCA(n_components=1)
data = pca1.fit_transform(temp)
print(data)
print("data的贡献率：{}".format(pca1.explained_variance_ratio_))
data = pd.DataFrame(data)
data.to_excel('降维后的词向量（纹饰）.xlsx')


