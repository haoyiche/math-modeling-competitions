import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from numba import jit

#导入数据数据
df = pd.read_csv("附件1 弱覆盖栅格数据(筛选) - 副本.csv")
df = np.array(df)
# print(df)
df2 = pd.read_excel("更新基站坐标.xlsx")
# df2 = df2.drop(["id"],axis = 1)
df2 = np.array(df2)
print(df2.shape)
print(df2[1][2])
print(df[1][2])
# print(df2.shape)

#####################################
@jit(nopython=True)#用于GPU加速
def func(df):
    W = 6824
    B = 0
    for j in range(df.shape[0]):
        x1y1 = df[j]#随机取点的坐标（x,y）
        for i in range(df2.shape[0]):#现有基站
            if(df2[i][2] == 0):
                b1 = df2[i][1]+1/2*5-1.732*(df2[i][0] - 0.866*5)
                b2 = df2[i][1]+1/2*5+1.732*(df2[i][0] + 0.866*5)
                b3 = df2[i][1]-5
                if((1.732*x1y1[0]+b1>=x1y1[1]) and (x1y1[1]>b3) and  (-1.732 * x1y1[0] + b2>= x1y1[1])):
                    B = B+x1y1[2]
                    break
            else:
                # print(B)
                b1 = df2[i][1] + 1 / 2 * 15 - 1.732*(df2[i][0] - 0.866 * 15)
                b2 = df2[i][1] + 1 / 2 * 15 + 1.732*(df2[i][0] + 0.866 * 15)
                b3 = df2[i][1] - 15
                if (1.732 * x1y1[0] + b1 >= x1y1[1]) and (x1y1[1]>b3) and (-1.732 * x1y1[0] + b2 >= x1y1[1]):
                    B = B + x1y1[2]
                    break
    return W,B


B,W= func(df)
print(B)
print(W)
