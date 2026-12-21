import numpy as np
import math
import pandas as pd
data =  pd.DataFrame(pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name=0))
data1 = pd.DataFrame(pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name=1))

gonghuocishu = 240 - (data1 == 0).astype(int).sum(axis = 1)#供货项中0的个数
print(gonghuocishu)
gp = pd.DataFrame(gonghuocishu)
dinghuo = 240 - (data == 0).astype(int).sum(axis = 1)
dp = pd.DataFrame(dinghuo)
# dp.to_excel('shu.xlsx')

print(data.loc[1].sum())
# for i in range(data1.shape[0]):
#     sum = data[i].sum()

print(data1.shape)

data_a = data.loc[data['材料分类']=='A'].reset_index(drop=True)#取出材料分类A类的单独分开
data_b = data.loc[data['材料分类']=='B'].reset_index(drop=True)
data_c = data.loc[data['材料分类']=='C'].reset_index(drop=True)


data1_a = data1.loc[data1['材料分类']=='A'].reset_index(drop=True)#取出材料分类A类的单独分开
data1_b = data1.loc[data1['材料分类']=='B'].reset_index(drop=True)
data1_c = data1.loc[data1['材料分类']=='C'].reset_index(drop=True)
# print(data_a)

# data_a.to_excel('订货A.xlsx')
# data_b.to_excel('订货B.xlsx')
# data_c.to_excel('订货C.xlsx')
#
#
# data_a.to_excel('A.xlsx')
# data_b.to_excel('B.xlsx')
# data_c.to_excel('C.xlsx')
#
# data1_a.to_excel('供货A.xlsx')
# data1_b.to_excel('供货B.xlsx')
# data1_c.to_excel('供货C.xlsx')


num_a = (data1_a == 0).astype(int).sum(axis = 1)#供货项中0的个数
num_b = (data1_b == 0).astype(int).sum(axis = 1)
num_c = (data1_c == 0).astype(int).sum(axis = 1)


# print(num_a)
num_a = (240 - np.array(num_a)).tolist()#240周中剩下不是0的天数
num_b = (240 - np.array(num_b)).tolist()
num_c = (240 - np.array(num_c)).tolist()
# print(num_a)

total_a = data1_a.sum(axis = 1).to_list()#对供货数的按列求和
total_b = data1_b.sum(axis = 1).to_list()
total_c = data1_c.sum(axis = 1).to_list()

# print(total_a)
#平均供货量
a = []
b = []
c = []
for i in range(len(total_a)):#求每一周的平均供货量
    a.append(total_a[i]/num_a[i])
for i in range(len(total_b)):
    b.append(total_b[i]/num_b[i])
for i in range(len(total_c)):
    c.append(total_c[i]/num_c[i])

data_a = pd.DataFrame(pd.read_excel('A.xlsx',sheet_name=0))
data_b = pd.DataFrame(pd.read_excel('B.xlsx',sheet_name=0))
data_c = pd.DataFrame(pd.read_excel('C.xlsx',sheet_name=0))


a = np.array(data_a)
a = np.delete(a,[0,1,2],axis=1)
b = np.array(data_b)
b = np.delete(b,[0,1,2],axis=1)
c = np.array(data_c)
c = np.delete(c,[0,1,2],axis=1)
a1 = a.tolist()
b1 = b.tolist()
c1 = c.tolist()
# print(a1)


def count(a1):
    tem1 = []
    for j in range(len(a1)):
        tem = []
        z = []
        for i in range(len(a1[j])):
            if a1[j][i]!=0:
                tem.append(z)
                z = []
            else:
                z.append(a1[j][i])
        list1 = [x for x in tem if x!=[]]
        tem1.append(list1)
    return tem1

def out2(tem1):
    tem = []
    for i in range(len(tem1)):
        if len(tem1[i]) == 0:
            tem.append(0)
        else:
            a = 0
            for j in range(len(tem1[i])):
                a = a+len(tem1[i][j])
            tem.append(a/len(tem1[i]))
    return tem

def out1(tem1):
    tem = []
    for i in range(len(tem1)):
        if len(tem1[i]) == 0:
            tem.append(0)
        else:
            tem.append(len(tem1[i]))
    return tem

tem1 = count(a1)
tem = out1(tem1)
print(tem)
tem = out2(tem1)
print(tem)


tem1 = count(b1)
tem = out1(tem1)
print(tem)
tem = out2(tem1)
print(tem)

tem1 = count(c1)
tem = out1(tem1)
print(tem)
tem = out2(tem1)
print(tem)