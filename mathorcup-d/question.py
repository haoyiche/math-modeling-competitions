import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_csv("附件2 现网站址坐标(筛选).csv")
df1 = pd.read_csv("附件1 弱覆盖栅格数据(筛选).csv")
x1 = df1['x']
y1 = df1['y']
z1 = df1['traffic']
x = df["x"]
y = df["y"]
plt.grid()

# plt.plot(x1,y1,z1,'.')
# plt.plot(x,y,'.',x1,y1,'*')

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x1,y1,z1,c = 'r',marker='.')
plt.show()
