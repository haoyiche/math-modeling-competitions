import pandas as pd
import numpy as np



df = pd.read_excel("data.xlsx")
print(df)

pre_days = 10
df['label'] = df['成交量'].shift(-pre_days)
print(df)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
sca_X = scaler.fit_transform(df.iloc[:,1:-1])
print(sca_X)
print(sca_X.shape)

mem_his_days = 5
from collections import deque
deq= deque(maxlen=mem_his_days)

X = []
for i in sca_X:
    deq.append(list(i))
    if len(deq) == mem_his_days:
        X.append(list(deq))
X_lately = X[-pre_days:]
X = X[:-pre_days]
print(len(X))
print(len(X_lately))



y = df['label'][mem_his_days-1:-pre_days]
print(y)



import numpy as np
X = np.array(X)
y = np.array(y)
print(X.shape)
print(y.shape)

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.15)


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense,Dropout

model =Sequential()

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
model.fit(X_train,y_train,batch_size=32,epochs=50,validation_data=(X_test,y_test))

