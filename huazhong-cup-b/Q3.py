from math import sqrt
import numpy as np
from numpy import concatenate
from matplotlib import pyplot
import pandas as pd

from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from tensorflow.keras import Sequential

from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dropout
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt



#滑块取数据函数，将时间序列数据转换成能够正常使用的无监督数据
def time_series_to_supervised(data, n_in=1, n_out=1,dropnan=True):
    """
    :param data:作为列表或2D NumPy数组的观察序列。需要。
    :param n_in:作为输入的滞后观察数（X）。值可以在[1..len（数据）]之间可选。默认为1。
    :param n_out:作为输出的观测数量（y）。值可以在[0..len（数据）]之间。可选的。默认为1。
    :param dropnan:Boolean是否删除具有NaN值的行。可选的。默认为True。
    :return:
    """
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    origNames = df.columns
    cols, names = list(), list()
    cols.append(df.shift(0))
    names += [('%s' % origNames[j]) for j in range(n_vars)]
    n_in = max(0, n_in)
    for i in range(n_in, 0, -1):
        time = '(t-%d)' % i
        cols.append(df.shift(i))
        names += [('%s%s' % (origNames[j], time)) for j in range(n_vars)]
    n_out = max(n_out, 0)
    for i in range(1, n_out+1):
        time = '(t+%d)' % i
        cols.append(df.shift(-i))
        names += [('%s%s' % (origNames[j], time)) for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg


data = pd.read_excel('data.xlsx')
print(data.head())
print(data.shape)

#去除相关性弱的指标
data1 = data.drop(['时间','开盘价','成交额','最高价','最低价','上证50指数','纳斯达克综合指数','东京日经225指数','成交量:上证综合指数','深市:股票:流通市值','中证500指数',"上证A股指数",'道琼斯工业平均指数','标准普尔500指数','法国巴黎CAC40指数','数字孪生','快手概念'],axis = 1)
# print(data1)
y2 =  data[['收盘价','成交量']]
y2 = np.array(y2)
print(y2[5328:].shape)
print(y2[5328:])
#进行最大最小归一化
scaler = MinMaxScaler(feature_range=(0,1))
scaledData1 = scaler.fit_transform(data1)
print(scaledData1.shape)


n_steps_in = 48 #历史时间长度
n_steps_out = 1 #预测时间长度
processedData1 = time_series_to_supervised(scaledData1,n_steps_in,n_steps_out)
# print(processedData1)

data_x = processedData1.loc[:,'0(t-48)':'33(t-1)']
data_y = processedData1.loc[:,'0':'1']

# print(data_x)
# print(data_y)

# train_X1 = data_x[0:5279]
# train_y = data_y[0:5279]
test_X2 = data_x[6240-n_steps_in-912-1:]
test_y2 = data_y[6240-n_steps_in-912-1:]
test_X2 = np.array(test_X2)
test_y2 = np.array(test_y2)
print(test_X2.shape)
print(test_y2.shape)

#划分训练集和测试集
train_X1,test_X1, train_y, test_y = train_test_split(data_x.values, data_y.values, test_size=0.15)
# reshape input to be 3D [samples, timesteps, features]
train_X = train_X1.reshape((train_X1.shape[0], n_steps_in, scaledData1.shape[1]))
test_X = test_X1.reshape((test_X1.shape[0], n_steps_in, scaledData1.shape[1]))
test_X2 = test_X2.reshape((test_X2.shape[0], n_steps_in, scaledData1.shape[1]))
print(train_X.shape, train_y.shape, test_X.shape, test_y.shape)
print(train_X1.shape)
print(test_y.shape)
print(test_X.shape)
# print(train_X1)



#构建LSTM神经网络
#design network
model = Sequential()
#input_shape千万不要写错！，第一个参数可以更改
model.add(LSTM(96,return_sequences=True, input_shape=(train_X.shape[1], train_X.shape[2])))
model.add(Dropout(0.08))
model.add(LSTM(64, return_sequences=False))  # returns a sequence of vectors of dimension 32
model.add(Dropout(0.08))
model.add(Dense(32))
model.add(Dropout(0.08))
model.add(Dense(2))
model.compile(loss='mse', optimizer='adam')
print(model.summary())
# fit network
history = model.fit(train_X, train_y, epochs=140, batch_size=48, validation_data=   (test_X, test_y), verbose=2,
                    shuffle=False)
# plot history
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='test')
plt.legend()
plt.show()



#进行预测
y_pre = model.predict(test_X2)
print(y_pre.shape)
y_st = y_pre[:,0]*((np.max(y2[:,0])-np.min(y2[:,0])))+np.min(y2[:,0])
# rmse = sqrt(mean_squared_error(y2[5328:,0], y_st))

mse=mean_squared_error(y2[5328:,0], y_st)
# calculate RMSE 均方根误差
rmse = sqrt(mean_squared_error(y2[5328:,0], y_st))
#calculate MAE 平均绝对误差
mae=mean_absolute_error(y2[5328:,0], y_st)
#calculate R square
r_square=r2_score(y2[5328:,0], y_st)
# 评估指标
print('均方根误差: %.6f' % rmse)
print('平均绝对误差: %.6f' % mae)
#画图
plt.figure(figsize=(16,8))
plt.plot(y2[5328:,0], label='true')
plt.plot(y_st, label='pre')
plt.legend()
plt.show()

y_st = pd.DataFrame(y_st)
# y_st.to_excel('收盘价的预测值.xlsx')