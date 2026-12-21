import pandas as pd
import numpy as np


#将除数字板块信息之外的数据转换成与数字板块信息的数据，即每天48条数据
df = pd.read_excel("数字板块信息.xlsx")
print(df)
data = df.drop(['时间'],axis=1)
# print(data)
data = np.array(data)
print(data.shape)
# print(data[0][0])
# print(data[1][0])
# print(data)
i = 0
j = 0
arrg = []

for i in range(0,6192,48):
    mid = []
    kai = 0
    shou = 0
    Max = 0
    Min = 0
    chej_l = 0
    chej_e = 0
    for j in range(48):
        kai +=data[i+j][0]
        shou += data[i+j][1]
        Max += data[i+j][2]
        Min += data[i+j][3]
        chej_l+=data[i+j][4]
        chej_e+=data[i+j][5]
    kai = kai/48
    mid.append(kai)
    shou = shou/48
    mid.append(shou)
    Max = Max/48
    mid.append(Max)
    Min = Min/48
    mid.append(Min)
    chej_l = chej_l/48
    mid.append(chej_l)
    chej_e = chej_e/48
    mid.append(chej_e)
    # print(mid)
    print(kai)
    arrg.append(mid)




arrg = np.array(arrg)
arrg = pd.DataFrame(arrg)
print(arrg)
arrg.to_excel('arrg.xlsx')
print(arrg.shape)

#将数字板块信息每天48条数据通过取平均的方式转换成每天1条数据
df = pd.read_excel("pca_数据.xlsx")
print(df)
# data = df.drop(['时间'],axis=1)
# print(data)
data = np.array(df)
print(data.shape)
# print(data[0][0])
# print(data[1][0])
# print(data)
i = 0
j = 0
arrg = []

for i in range(0,6192,48):
    mid = []
    kai = 0
    for j in range(48):
        kai +=data[i+j][0]
    kai = kai/48
    mid.append(kai)
    arrg.append(mid)




arrg = np.array(arrg)
arrg = pd.DataFrame(arrg)
print(arrg)
arrg.to_excel('arrg_pca.xlsx')
print(arrg.shape)