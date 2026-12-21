import matplotlib.pyplot as plt
import numpy as np

from jia import *
from ann import *

dm = Data_Manager()
dm.load_test_data()
print(field,'\n',machine,'\n',season,'\n',period,'\n',years,'\n',time_series)

for f in range(field_len):
    print(field[f], dm.test_X0[f].shape)
for f in range(field_len):
    for p in range(period_len):
        print(field[f], period[p], dm.test_X0[f, p].shape)

for f in range(field_len):
    for p in range(period_len):
        for m in range(machine_len):
            print(field[f], period[p], machine[f][m], dm.test_X0[f, p, m].shape)
f = np.where(field == '风场2')[0][0]
p = np.where(period == '秋_13')[0][0]
m = np.where(machine[f] == 'x37')[0][0]
print(f)
print(field[f], period[p], machine[f][m], dm.test_X0[f, p, m].shape)

# 训练集
"""
               [风场, 时段, 风机, 时刻, 特征]f = 0
self.X_ : shape: (2, 17507, 25, 120, 2)    机舱数据，用作训练；特征 ['变频器电网侧有功功率', '外界温度']m = 0
self.X0 : shape: (2, 17507, 25, 120, 2)    机舱数据，用作训练；特征 ['风速', '风向']print(field[f])
self.Y0 : shape: (2, 17507, 25,  20, 2)    机舱数据，用作训练；特征 ['风速', '风向']print(machine[f][m])
print(dm.X0[f, :, m, ...].shape)
               [风场, 时段]
self.S  : shape: (2, 17507)                季节数据，用作训练f = 0
p = 0
               [风场, 时段, 时刻, 特征]m = 0
self.W  : shape: (2, 17507, 14, 2)         气象数据，用作训练；特征 ['风速', '风向']print(field[f])
print(period[p])
                    [风场, 时段, 风机, 特征]print(machine[f][m])
self.weather : shape: (2, 17520, 26, 2)    机舱数据+气象数据；特征 ['风速', '风向']print(dm.test_X0[f, p, m, ...].shape)
"""
# 访问风场1，全部时段，风机x26的机舱数据
f = 0
m = 0
print(field[f])
print(machine[f][m])
print(dm.X0[f, :, m, ...])
print(dm.weather['data'])



# 测试集

"""
                    [风场, 时段, 风机, 时刻, 特征]
self.test_X_ : shape: (2, 80, 25, 120, 2)       机舱数据，用作测试；特征 ['变频器电网侧有功功率', '外界温度']
self.test_X0 : shape: (2, 80, 25, 120, 2)       机舱数据，用作测试；特征 ['风速', '风向']

                    [风场, 时段, 时刻, 特征]
self.test_W  : shape: (2, 80, 14, 2)            气象数据，用作测试；特征 ['风速', '风向']
"""
f = 0
p = 0
m = 0
print(field[f])
print(period[p])
print(machine[f][m])
print(dm.test_X0[f, p, m, ...].shape)


# 划分训练集和验证集
# 借用C语言指针的思想，我们将通过索引来访问数据。
times = 10    # 生成10个验证集
dm.generate_indexes(times)

print(dm.train_indexes)
print(dm.val_indexes)

# 访问训练集
# 训练集获取索引的方法dm.get_indexes(f)

f = 0
print(field[f])
t = 0    # 第 t 个验证集
indexes = dm.get_indexes(f)
# 对应的 [‘变频器电网侧有功功率’, ‘外界温度’] 数据
print(dm.X_[f, indexes, ...].shape)

# 对应的 [‘风速’, ‘风向’] 数据

print(dm.X0[f, indexes, ...].shape)
# 对应的答案（Y）
print(dm.Y0[f, indexes, ...].shape)

# 对应的季节
print(dm.S[f, indexes, ...])
# 对应的气象数据
print(dm.W[f, indexes].shape)

# 访问验证数据
# 访问风场1第2个验证数据

f = 0
print(field[f])
t = 1    # 第 t 个验证集
indexes = dm.val_indexes[field[f]][t]
val_data = dm.X0[f, indexes, ...]
print(val_data.shape)


# 访问测试数据
# 测试数据除了不用索引，其他基本一样，不过不存在self.test_S，因为测试数据时段的顺序和peroid一致
f = 0
print(field[f])
print(dm.test_X_[f, ...].shape)
f = 0
print(field[f])
print(dm.test_X0[f, ...].shape)
f = 0
print(field[f])
print(dm.test_W[f, ...].shape)
print(time_series)
f = np.random.randint(0, field_len)
p = np.random.randint(0, period_len)
m = np.random.randint(0, machine_len)
print(dm.W[0,:240,0,1])
print(dm.W[0,:240,0,0])
print('风场', field[f])
print('时段', period[p])
print('风机', machine[0][24])
# x[...,0] 并不能替换为x[:,0] ，而是需要替换为x[:,:,0]
z_1 = np.arange(240)
# spd_1 = dm.X0[0, ... ,24, 1, 0]
# dir_1 = dm.X0[0, ..., 24, 1, 1]
spd_1 = dm.X0[0,1000:1240,24,119,0]
dir_1 = dm.X0[0,1000:1240,24,119,1]
print(dir_1)
print(spd_1)
spd_2 = dm.W[0,1012:1252,0,0]
dir_2 = dm.W[0,1012:1252,0,1]
print(spd_2)
print(dir_2)
print(spd_2.shape,dir_2.shape)
z_2 = np.arange(240)
fig, ax = plt.subplots(2, 2, figsize=(10 * 2, 10))



ax[0, 0].set_xlabel('时间')
ax[0, 0].set_ylabel('风速')
ax[0, 0].plot(z_1, spd_1, label='spd_1')
ax[0, 0].legend()

ax[0, 1].set_xlabel('时间')
ax[0, 1].set_ylabel('风向')
ax[0, 1].plot(z_1, dir_1, label='dir_1')
ax[0, 1].legend()

ax[1, 0].set_xlabel('时间')
ax[1, 0].set_ylabel('风速')
ax[1, 0].plot(z_2, spd_2, label='spd_2')
ax[1, 0].legend()

ax[1, 1].set_xlabel('时间')
ax[1, 1].set_ylabel('风向')
ax[1, 1].plot(z_2, dir_2, label='dir_2')
ax[1, 1].legend()


plt.show()


spd_21 = ((spd_2-np.min(spd_2))/(np.max(spd_2)-np.min(spd_2)))
dir_21 = (dir_2-np.min(dir_2))/(np.max(dir_2)-np.min(dir_2))
# spd_21 = (spd_2 - np.mean(spd_2)) / np.std(spd_2)
# dir_21 = (dir_2 - np.mean(dir_2)) / np.std(spd_2)
print(spd_21)
print(dir_21)
fig1, ax1 = plt.subplots(2, 2, figsize=(10 * 2, 10))



ax1[0, 0].set_xlabel('时间')
ax1[0, 0].set_ylabel('风速')
ax1[0, 0].plot(z_1, spd_1, label='spd_1')
ax1[0, 0].legend()

ax1[0, 1].set_xlabel('时间')
ax1[0, 1].set_ylabel('风向')
ax1[0, 1].plot(z_1, dir_1, label='dir_1')
ax1[0, 1].legend()

ax1[1, 0].set_xlabel('时间')
ax1[1, 0].set_ylabel('风速')
ax1[1, 0].plot(z_2, spd_21, label='spd_21')
ax1[1, 0].legend()

ax1[1, 1].set_xlabel('时间')
ax1[1, 1].set_ylabel('风向')
ax1[1, 1].plot(z_2, dir_21, label='dir_21')
ax1[1, 1].legend()


plt.show()


spd = []
dir = []
for i in range(1000,1240):
    spd_mean = np.mean(dm.X0[0, i, 24, ..., 0])
    dir_mean = np.mean(dm.X0[0, i, 24, ..., 1])
    spd.append(spd_mean)
    dir.append(dir_mean)

spd = np.array(spd)
dir = np.array(dir)
print(spd.shape)


fig2, ax2 = plt.subplots(2, 2, figsize=(10 * 2, 10))



ax2[0, 0].set_xlabel('时间')
ax2[0, 0].set_ylabel('风速')
ax2[0, 0].plot(z_1, spd, label='spd_mean')
ax2[0, 0].legend()

ax2[0, 1].set_xlabel('时间')
ax2[0, 1].set_ylabel('风向')
ax2[0, 1].plot(z_1, dir, label='dir_mean')
ax2[0, 1].legend()

ax2[1, 0].set_xlabel('时间')
ax2[1, 0].set_ylabel('风速')
ax2[1, 0].plot(z_2, spd_2, label='spd_W')
ax2[1, 0].legend()

ax2[1, 1].set_xlabel('时间')
ax2[1, 1].set_ylabel('风向')
ax2[1, 1].plot(z_2, dir_2, label='dir_W')
ax2[1, 1].legend()


plt.show()

import matplotlib.pyplot as plt


plt.title('气象数据与机舱数据风速图')  # 折线图标题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 显示汉字
plt.xlabel('时间')  # x轴标题
plt.ylabel('风速')  # y轴标题
plt.plot(z_1, spd_21, marker='o', markersize=3)  # 绘制折线图，添加数据点，设置点的大小
plt.plot(z_1, spd, marker='o', markersize=3)

# for a, b in zip(z_1, spd_21):
#     plt.text(a, b, b, ha='center', va='bottom', fontsize=10)  # 设置数据标签位置及大小
# for a, b in zip(z_1, spd):
#     plt.text(a, b, b, ha='center', va='bottom', fontsize=10)
plt.legend(['spd_W', 'spd'])  # 设置折线名称

plt.show()




plt.title('气象数据与机舱数据风向图')  # 折线图标题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 显示汉字
plt.xlabel('时间')  # x轴标题
plt.ylabel('风风向')  # y轴标题
plt.plot(z_1, dir_21, marker='o', markersize=3)  # 绘制折线图，添加数据点，设置点的大小
plt.plot(z_1, dir, marker='o', markersize=3)


plt.legend(['dir_W', 'dir'])  # 设置折线名称
plt.show()




spd_te = dm.X_[0,1000:1240,24,119,1]
plt.title('气象数据与温度图')  # 折线图标题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 显示汉字
plt.xlabel('时间')  # x轴标题
plt.ylabel('风风向')  # y轴标题
plt.plot(z_1, spd_te, marker='o', markersize=3)  # 绘制折线图，添加数据点，设置点的大小
plt.plot(z_1, spd_2, marker='o', markersize=3)


plt.legend(['spd_te', 'spd_2'])  # 设置折线名称
plt.show()