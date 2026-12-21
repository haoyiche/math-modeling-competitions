import pandas as pd

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题
gaojia = pd.read_excel('高钾玻璃数据.xlsx')
qianbei = pd.read_excel('铅钡玻璃数据.xlsx')
gaojia = gaojia.drop('是否风化',axis = 1)
qianbei = qianbei.drop('是否风化',axis = 1)



#进行标准化
gaojia = (gaojia-gaojia.min())/(gaojia.max()-gaojia.min())
print(gaojia)
qianbei =(qianbei-qianbei.min())/(qianbei.max()-qianbei.min())
# print(qianbei)
#进行指标删除：删除类间影响分类的大量元素的指标
gaojia = gaojia.drop(['SiO2','K2O','PbO','BaO','SrO'],axis=1)
qianbei = qianbei.drop(['二氧化硅(SiO2)','氧化钾(K2O)','氧化铅(PbO)','氧化钡(BaO)','氧化锶(SrO)'],axis=1)
# gaojia = gaojia.drop(['二氧化硅(SiO2)','氧化钾(K2O)'],axis=1)
# print(gaojia)
# gaojia.to_excel('gaojia.xlsx')
# qianbei.to_excel('qianbei1.xlsx')
#进行聚类
from sklearn.cluster import KMeans
model1 = KMeans(n_clusters=4,max_iter=100)
model1.fit(gaojia)
print(model1.cluster_centers_)
print(model1.labels_)
# print(model1.n_iter_)
# print(y_pred1)
#SSE
# km=KMeans(n_clusters=3)
# km.fit(gaojia)
# y1=km.predict(gaojia)

#灵敏度分析
SC = []
#
from sklearn import metrics
for i in range(2,100):
    km=KMeans(n_clusters=7,random_state=7,n_init=i)
    km.fit(qianbei)
    y1=km.predict(qianbei)

    #SC
    sc=metrics.silhouette_score(qianbei,y1)
    SC.append(sc)


print(SC)


import matplotlib.pyplot as plt
plt.plot(SC)
# plt.title('铅钡轮廓系数随最大迭代次数次数变化',fontdict={'size':18})
plt.grid()
plt.show()


#进行最优聚类数的选择
SC = []
from sklearn import metrics
for i in range(2,18):
    km=KMeans(n_clusters=i,random_state=7)
    km.fit(qianbei)
    y1=km.predict(qianbei)
    #SC
    sc=metrics.silhouette_score(qianbei,y1)
    SC.append(sc)
print(SC)
import matplotlib.pyplot as plt
plt.plot(SC)
# plt.title('高钾轮廓系数随聚类数变化',fontdict={'size':18})
plt.grid()
plt.show()

