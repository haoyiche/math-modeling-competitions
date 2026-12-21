import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
from pandas import read_csv
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
import numpy as np
from jia import *

dm = Data_Manager()
dm.load_test_data()
global i
i = 0
# dataframe = read_csv('Wind_Data_10_daily.csv',
# header=0, sep=";", squeeze=True, parse_dates=True)
dataset = dm.weather['data'][0,...,0,0]
dataset = ((dataset-np.min(dataset))/(np.max(dataset)-np.min(dataset)))
print(dataset.shape)
print(dataset)
# for j in range(len(dataframe)):
#     dataframe1 = dm.weather['data'][0,j,0,0]
#     # dataframe2 = list(dataframe1)
#     while i<len(dm.weather['data'][0,...,0,0]):
#         dataframe1.append(dm.weather['data'][0,i,25,0])
#         i+=1
#         if i % 12 == 0:
#             break
# dataframe1 = dm.weather['data'][0, i:i + 13, 25, 0]
dataframe1 = dataset[i:i+13]
dataframe1 = list(dataframe1)
dataframe1.append(dm.weather['data'][0,i+12,0,0])
i+=1
while i< len(dataset):
    x = 0
    while i<len(dataset):
        dataframe1.append(dataset[i])
        x+=1
        i+=1
        if x == 13:
            dataframe1.append(dm.weather['data'][0,i-1,0,0])
            break

print(dataframe1)
dataframe = np.array(dataframe1)

# dataframe = np.array(dataframe)
dataframe = np.matrix(dataframe).T
print(dataframe.shape)
#
# weatherframe = dm.W[0,...]
# print(weatherframe.shape)
# # dataframe = np.matrix(dataframe)
# print(weatherframe)
# print(dataframe.shape)
# print(dataframe)
dataframe = dataframe[0:3000]

print(dataframe)

# dataframe = dataframe.drop('Wind Direction daily mean', 1)
# dataframe = dataframe.drop('Wind Speed daily max', 1)
# dataframe = dataframe.drop('Wind Speed daily min', 1)
# dataframe = dataframe.drop('Minute', 1)
# dataframe = dataframe.drop('Year', 1)
# dataframe = dataframe.drop('Month', 1)
# dataframe = dataframe.drop('Day', 1)
# dataframe = dataframe.drop('Hour', 1)

print(dataframe)


dataset = dataframe
# dataset = ((dataset-np.min(dataset))/(np.max(dataset)-np.min(dataset)))
print(dataset.shape)

train_size = int(len(dataset) * 0.67)
test_size = len(dataset) - train_size
train, test = dataset[0:train_size,:], dataset[train_size:len(dataset),:]
print(len(train), len(test))

# def create_dataset(dataset, look_back=1):
#     dataX, dataY = [], []
#     for i in range(len(dataset)-look_back-1):
#         a = dataset[i:(i+look_back), 0]
#         dataX.append(a)
#         dataY.append(dataset[i + look_back, 0])
#     return np.array(dataX), np.array(dataY)
def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset)-look_back-1):
        a = dataset[i:(i+look_back), 0]
        dataX.append(a)
        dataY.append(dataset[i + look_back, 0])
    return np.array(dataX), np.array(dataY)

# reshape into X=t and Y=t+1
look_back = 1

trainX, trainY = create_dataset(train, look_back)
print(trainX.shape,trainY.shape)
testX, testY = create_dataset(test, look_back)
print(trainX)
print(trainY)
print(len(testX))

import matplotlib.pyplot as plt
import pandas
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(8, input_dim=look_back, activation='relu'))
model.add(Dense(1))
model.compile(loss='mean_squared_error', optimizer='adam')
model.fit(trainX, trainY, epochs=200, batch_size=2, verbose=2)


import math
# Estimate model performance
trainScore = model.evaluate(trainX, trainY, verbose=0)
print('Train Score: %.2f MSE (%.2f RMSE)' % (trainScore, math.sqrt(trainScore)))
testScore = model.evaluate(testX, testY, verbose=0)
print('Test Score: %.2f MSE (%.2f RMSE)' % (testScore, math.sqrt(testScore)))


trainPredict = model.predict(trainX)
testPredict = model.predict(testX)

# shift train predictions for plotting
trainPredictPlot = np.empty_like(dataset)
trainPredictPlot[:, :] = np.nan
trainPredictPlot[look_back:len(trainPredict)+look_back, :] = trainPredict

# shift test predictions for plotting
testPredictPlot = np.empty_like(dataset)
testPredictPlot[:, :] = np.nan
testPredictPlot[len(trainPredict)+(look_back*2)+1:len(dataset)-1, :] = testPredict

# plot baseline and predictions
plt.plot(dataset)
plt.plot(trainPredictPlot)
plt.plot(testPredictPlot)
plt.xlabel('Days')
plt.ylabel('Wind Speed (Km/hr) at 10m')
plt.show()


import numpy
import matplotlib.pyplot as plt
import pandas
import math
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error


# dataframe = read_csv('Wind_Data_10_daily.csv',
# header=0, sep=";", squeeze=True, parse_dates=True)
# print(dataframe)
#
# dataframe = dataframe.drop('Wind Direction daily mean', 1)
# dataframe = dataframe.drop('Wind Speed daily max', 1)
# dataframe = dataframe.drop('Wind Speed daily min', 1)
# dataframe = dataframe.drop('Minute', 1)
# dataframe = dataframe.drop('Year', 1)
# dataframe = dataframe.drop('Month', 1)
# dataframe = dataframe.drop('Day', 1)
# dataframe = dataframe.drop('Hour', 1)
dataframe = dataframe[0:3000]
print(dataframe)

dataset = dataframe
print(dataset.shape)

scaler = MinMaxScaler(feature_range=(0, 1))
dataset = scaler.fit_transform(dataset)

# split into train and test sets
train_size = int(len(dataset) * 0.67)
test_size = len(dataset) - train_size
train, test = dataset[0:train_size,:], dataset[train_size:len(dataset),:]
print(len(train), len(test))


import numpy as np
# convert an array of values into a dataset matrix
def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset)-look_back-1):
        a = dataset[i:(i+look_back), 0]
        dataX.append(a)
        dataY.append(dataset[i + look_back, 0])
    return np.array(dataX), np.array(dataY)

# reshape into X=t and Y=t+1
look_back = 1
trainX, trainY = create_dataset(train, look_back)
testX, testY = create_dataset(test, look_back)
# reshape input to be [samples, time steps, features]
trainX = np.reshape(trainX, (trainX.shape[0], 1, trainX.shape[1]))
testX = np.reshape(testX, (testX.shape[0], 1, testX.shape[1]))
print(trainX.shape,trainY.shape)
# model = Sequential()
# model.add(LSTM(4, input_shape=(1, look_back)))
# model.add(Dense(1))
# model.compile(loss='mean_squared_error', optimizer='adam')


model = Sequential()
model.add(LSTM(50, input_shape=(trainX.shape[1], trainX.shape[2])))
model.add(Dense(1))
model.compile(loss='mae', optimizer='adam')
print(model.summary())

model.fit(trainX, trainY, epochs=100, batch_size=2, verbose=2)

# make predictions
trainPredict = model.predict(trainX)
testPredict = model.predict(testX)
# invert predictions
trainPredict = scaler.inverse_transform(trainPredict)
trainY = scaler.inverse_transform([trainY])
testPredict = scaler.inverse_transform(testPredict)
testY = scaler.inverse_transform([testY])
# calculate root mean squared error
trainScore = math.sqrt(mean_squared_error(trainY[0], trainPredict[:,0]))
print('Train Score: %.2f RMSE' % (trainScore))
testScore = math.sqrt(mean_squared_error(testY[0], testPredict[:,0]))
print('Test Score: %.2f RMSE' % (testScore))

# calculate mean absolute error
trainScore = mean_absolute_error(trainY[0], trainPredict[:,0])
print('Train Score: %.2f MAE' % (trainScore))
testScore = mean_absolute_error(testY[0], testPredict[:,0])
print('Test Score: %.2f MAE' % (testScore))

    # shift train predictions for plotting
trainPredictPlot = np.empty_like(dataset)
trainPredictPlot[:, :] = np.nan
trainPredictPlot[look_back:len(trainPredict)+look_back, :] = trainPredict
# shift test predictions for plotting
testPredictPlot = np.empty_like(dataset)
testPredictPlot[:, :] = np.nan
testPredictPlot[len(trainPredict)+(look_back*2)+1:len(dataset)-1, :] = testPredict
# plot baseline and predictions
plt.plot(scaler.inverse_transform(dataset))
plt.plot(trainPredictPlot)
plt.plot(testPredictPlot)
plt.xlabel('Days')
plt.ylabel('Wind Speed (Km/hr) at 10m')
plt.show()