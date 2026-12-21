import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from numba import jit

#导入数据数据
df = pd.read_csv("附件1 弱覆盖栅格数据(筛选) - 副本.csv")
df = np.array(df)
# print(df)
fu = pd.read_excel("1.xlsx")#划分的密集区域
fu1 =fu.drop(["flag"],axis = 1)
fu1 = np.array(fu1)
df2 = pd.read_csv("附件2 现网站址坐标(筛选).csv")
df2 = df2.drop(["id"],axis = 1)
df2 = np.array(df2)
# print(df2.shape)

#####################################
@jit(nopython=True)#用于GPU加速
def func(df,fu1,ththa):
    W = 0#总成本
    B = 0#每个点的业务量
    mic = []#存放微基站的坐标的一个存放元组的列表（x,y）
    Wic = []#存放宏基站的坐标的一个存放元组的列表
    x1y1 = df[0]
    #############第一个随机点
    flag = 1
    F = 0
    for i in range(0, 36, 2):
        x1 = fu1[0 + i:2 + i]  # 密集区的坐标格式为2*2
        if (x1y1[0] >= x1[0][0] and x1y1[0] <= x1[1][0] and x1y1[1] >= x1[0][1] and x1y1[1] <= x1[1][1]):  # 对是否在密集区进行判断，若在则保存成本和业务量
            W += 10
            B = B + x1y1[2]
            Wic.append((x1y1[0], x1y1[1]))
            flag = 1  # 标志对于xy这个点已经入密集区
            F = x1y1[3] - ththa*10
            break  # 跳出
        flag = 0  # 若是没有跳出则说明xy点不在密集区
    if flag == 0:
        W = W + 1
        B = B + x1y1[2]
        F = x1y1[3] - ththa
        mic.append((x1y1[0], x1y1[1]))
    ####################
    for j in range(1,df.shape[0]):
        flag_c2 = 1
        x1y1 = df[j]#随机取点的坐标（x,y）
        for i in range(df2.shape[0]):#现有基站
            Wic_flag = 0
            mic_flag = 0
            x5y5 = df2[i]
            distance = ((x1y1[0]-x5y5[0])**2+(x1y1[1]-x5y5[1])**2)**0.5
            if(distance<=10):
                B = B+x1y1[2]
            else:
                for (x, y) in Wic:#判断与已建宏基站的距离
                    if (((x1y1[0] - x) ** 2 + (x1y1[1] - y) ** 2) ** 0.5 <= 30):
                        B = B + x1y1[2]
                        Wic_flag = 1
                        break
                    Wic_flag = 0
                if Wic_flag == 0:
                    for (x, y) in mic:#判断已建微基站的距离
                        if (((x1y1[0] - x) ** 2 + (x1y1[1] - y) ** 2) ** 0.5 <= 10):
                            B = B + x1y1[2]
                            mic_flag = 1
                            # print(11111)
                            break
                        mic_flag = 0
                if (Wic_flag == 0 and mic_flag == 0):#若在距离外则开始建站
                    # print(11111)#没
                    for i in range(0, 36, 2):
                        x1 = fu1[0 + i:2 + i]  # 密集区的坐标格式为2*2
                        if (x1y1[0] >= x1[0][0] and x1y1[0] <= x1[1][0] and x1y1[1] >= x1[0][1] and x1y1[1] <= x1[1][1]):  # 对是否在密集区进行判断，若在则保存成本和业务量
                            F1 = F + x1y1[3]-ththa*10
                            if(F<F1):
                                W += 10
                                B = B + x1y1[2]
                                Wic.append((x1y1[0], x1y1[1]))
                                F = F1
                                break  # 跳出
                            else:
                                flag_c1=1
                                flag_c2=1
                        else:
                            F1 = F + x1y1[3] - ththa
                            if (F < F1):
                                W += 1
                                B = B + x1y1[2]
                                mic.append((x1y1[0], x1y1[1]))
                                F = F1        #更新F函数
                                break  # 跳出
                            else:
                                flag_c1 = 1
                                flag_c2 = 1
                        if(flag_c1 == 1):#用来出循环，多次跳出跳到随机选点步骤
                            break
            if(flag_c2 == 1):
                break
    return B,W,Wic,mic



start = time.perf_counter()
W = 0
B = 0
mic = []
Wic = []
Bx = []
Wx = []

#######用来循环寻找参数
# ththa = pd.read_excel("数据.xlsx")
# print(ththa)
# j = 0
# for i in ththa:
#     print('结果')
#     j = j+1
#     print(j)
#     B, W, Wic, mic = func(df, fu1,i)
#     Bx.append(B)
#     Wx.append(W)
#     print('代价  :',W)
#     print('业务量:',B)
#     print(len(Wic))
#     print(len(mic))
# Bx = pd.DataFrame(Bx)
# Wx = pd.DataFrame(Wx)
# Bx.to_csv("Bx1.csv")
# Wx.to_csv("Wx1.csv")

thta = 0.00023#根据导数图选取的最佳参数
B, W, Wic, mic = func(df, fu1,thta)
print(B)
print(W)
print(Wic)
Wic = pd.DataFrame(Wic)
mic = pd.DataFrame(mic)
Wic.to_csv("宏基站选址坐标.csv")
mic.to_csv("微基站选址坐标.csv")

print(Wic)




