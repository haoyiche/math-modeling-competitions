import numpy as np
import pandas as pd
import datetime

df = pd.read_excel("data.xlsx")
# print(df)
pre_days = 1
df['label'] = df['成交量'].shift(-pre_days)
df.dropna(inplace = True)
print(df)

df1 = df.iloc[:,1:-1]
cluo = ['成交量','VMA','VMACD','美国:美元兑人民币','恒生指数','美国:欧元兑美元','成交金额:上证综合指数','互联网电商','成交量:上证综合指数','EXPMA','MA',
       '俄罗斯RTS指数','BBI','BOLL','创业板指数','KDJ','沪深300指数','BIAS','OBV','RSI','MTM','深证成份指数','深证综合指数','数字媒体','道琼斯工业平均指数','中证500指数','互联网','ARBR','上证A股指数',
       '上证综合指数','标准普尔500指数','意大利MIB指数','深市:股票:流通市值','法国巴黎CAC40指数','沪市:股票:流通市值','美国证交所','伦敦金融时报100指数','快手概念','数字孪生']
# cluo = ['开盘价','收盘价','最高价','最低价','成交量','成交额']
# cluo = ['成交量']
df2 = df1[cluo]
print(df2)
from sklearn.preprocessing import StandardScaler
scaler =  StandardScaler()
sca_X = scaler.fit_transform(df2)
# print(X.shape)
print(sca_X)



mem_his_days = 5
from collections import deque
deq = deque(maxlen=mem_his_days)
X = []
for i in sca_X:
    deq.append(list(i))
    if len(deq)==mem_his_days:
        X.append(list(deq))
        # print(X)
X_lately = X[-pre_days:]
X = X[:-pre_days]
print(len(X_lately))
print(len(X))
y =  df['label'][mem_his_days-1:-pre_days]
# print(df2)
print(y)

# print(X.shape)
# print(sca_X)
# print(y)
# print(len(y))

X = np.array(X)
y = np.array(y)
y = (y-np.mean(y))/np.std(y)
print(X.shape)
print(y.shape)


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,shuffle=False,test_size=0.15)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense,Dropout
model = Sequential()
model.add(LSTM(10,input_shape = X.shape[1:],activation='relu',return_sequences=True))
model.add(Dropout(0.1))

model.add(LSTM(10,activation='relu',return_sequences=True))
model.add(Dropout(0.1))
model.add(LSTM(10,activation='relu'))
model.add(Dropout(0.1))


model.add(Dense(10,activation='relu'))
model.add(Dropout(0.1))

model.add(Dense(1))


model.compile(optimizer='adam',loss='mse',metrics=['mape'])

model.fit(X_train,y_train,batch_size=48,epochs=50,validation_data=(X_test,y_test))