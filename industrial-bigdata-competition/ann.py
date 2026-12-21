import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat

# data = loadmat('ex4data1.mat')
# print(data)

# X = data['X']
# y = data['y']
# print(X.shape,y.shape)
#向量化标签
#将5000 * 1的标签向量转换为了5000* 10 的向量，每一列向量仅有0和1表示数字，用于后面计算代价函数
from sklearn.preprocessing import OneHotEncoder
# encoder = OneHotEncoder(sparse=False)
# y_onehot = encoder.fit_transform(y)
# print(y_onehot.shape)

# print(y[0],y_onehot[0,:])

def sigmod(z):
    return 1/(1+np.exp(-z))
#构建神经网络
def forward_propagate(X,thta1,thta2):
    m = X.shape[0]
    a1 = np.insert(X,0,values=np.ones(m),axis=1)
    z2 = a1 * thta1.T
    a2 = np.insert(sigmod(z2),0,values=np.ones(m),axis=1)
    z3 = a2 * thta2.T
    h = sigmod(z3)
    return a1,z2,a2,z3,h

#计算代价函数
def cost(params,input_size,hidden_size,num_labels,X,y,learning_rate):
    m = X.shape[0]
    X = np.matrix(X)
    y = np.matrix(y)

    #按照输入层隐藏层建立参数矩阵
    # 将展平的参数矩阵重组为对应层数维度的参数矩阵，为后面高级优化算法的传入参数做准备
    thta1 = np.matrix(np.reshape(params[:hidden_size * (input_size + 1)],(hidden_size,(input_size + 1))))
    thta2 = np.matrix(np.reshape(params[hidden_size * (input_size + 1):],(num_labels,  (hidden_size+1))))

    a1,z2,a2,z3,h = forward_propagate(X,thta1,thta2)

    J = 0
    for i in range(m):
        #理解为相当于是对多个逻辑回归求代价函数，首先，逻辑回归求代价函数的y是m*1为的，但是对于我们这里的神经网络来讲，是成为了m * 10维，所以我们每次仅对一个列向量求代价函数
        first_term = np.multiply(-y[i,:],np.log(h[i,:]))
        second_term = np.multiply((1-y[i,:]),np.log(1-h[i,:]))
        J+= np.sum(first_term - second_term)

    J /=m
    #加上处理第零列的参数的正则项
    J += (float(learning_rate)/(2*m)) * (np.sum(np.power(thta1[:,1:],2)) + np.sum(np.power(thta2[:,1:],2)))
    return J
# #确定输入层的个数
# input_size = 400
# #确定隐藏神经元的个数（经验）
# hidden_size = 25
# #输出层的个数（按分类数确定）
#
# num_labels = 10
# learning_rate = 1
#
# params = (np.random.random(size=hidden_size * (input_size + 1) + num_labels * (hidden_size + 1 )) - 0.5) *0.25#随机化参数并展平成列向量
#
# m = X.shape[0]
# X = np.matrix(X)
# y = np.matrix(y)

# thta1 = np.matrix(np.reshape(params[:hidden_size * (input_size + 1)], (hidden_size, (input_size + 1))))
# thta2 = np.matrix(np.reshape(params[hidden_size * (input_size + 1):], (num_labels, (hidden_size + 1))))
#
# print(thta1.shape,thta2.shape)
#
# a1,z2,a2,z3,h = forward_propagate(X,thta1,thta2)
# print(a1.shape,z2.shape,a2.shape,z3.shape,h.shape)
#
#
# print(cost(params,input_size,hidden_size,num_labels,X,y_onehot,learning_rate))
#

def sigmod_gradient(z):
    return np.multiply(sigmod(z),(1-sigmod(z)))
#优化thta1和thta2
#反向传播过程见图片IMG_20211007_113934.jpg
def backprop(params,input_size,hidden_size,num_labels,X,y,learning_rate):
    m = X.shape[0]
    X = np.matrix(X)
    y = np.matrix(y)


    thta1 = np.matrix(np.reshape(params[:hidden_size * (input_size+1)],(hidden_size,(input_size+1))))
    thta2 = np.matrix(np.reshape(params[hidden_size * (input_size+1):],(num_labels,(hidden_size+1))))

    a1,z2,a2,z3,h = forward_propagate(X,thta1,thta2)

    J = 0
    #用于存放thta1和thta2的梯度
    delta1 = np.zeros(thta1.shape)
    delta2 = np.zeros(thta2.shape)

    #计算每一行的损失函数，计算5000此
    for i in range(m):
        frist_term = np.multiply(-y[i,:],np.log(h[i,:]))
        second_term = np.multiply((1-y[i,:]),np.log(1 - h[i,:]))
        J += np.sum(frist_term - second_term)
    J /=m
    #计算正则项
    J += (float(learning_rate)/(2 * m)) *(np.sum(np.power(thta1[:,1:],2)) + np.sum(np.power(thta2[:,1:],2)))
    #算反向的时候是一行一行去计算的
    for t in range(m):
        #分出每一行
        a1t = a1[t,:]
        z2t = z2[t,:]
        a2t = a2[t,:]
        ht = h[t,:]
        yt = y[t,:]
        #链式求导法则反向传播，见图片img.png
        d3t = ht - yt
        z2t = np.insert(z2t,0,values=np.ones(1))
        d2t = np.multiply((thta2.T * d3t.T).T,sigmod_gradient(z2t))
        #随着样本的变化不停的梯度的值，梯度不停的积累
        delta1 = delta1 + (d2t[ :,1:]).T * a1t
        delta2 = delta2 +   d3t.T  *    a2t
    #最后对这个梯度求一个平均
    delta1 = delta1 / m
    delta2 = delta2 / m
    #加上正则化项
    delta1[:,1:] = delta1[:,1:] + (thta1[:,1:] * learning_rate) / m
    delta2[:,1:] = delta2[:,1:] + (thta2[:,1:] * learning_rate) / m
    #将两个梯度展平后拼接在一起
    grad = np.concatenate((np.ravel(delta1),np.ravel(delta2)))

    return J,grad

# J,grab = backprop(params,input_size,hidden_size,num_labels,X,y_onehot,learning_rate)
# print(J,grab.shape)
#
# from scipy.optimize import minimize
# # jac=True时我们传入的函数返回值必须有代价函数和梯度两个返回值
# fmin = minimize(fun=backprop, x0 = params,args=(input_size,hidden_size,num_labels,X,y_onehot,learning_rate),
#                 method='TNC',jac=True,options={'maxiter':250})
# print(fmin)

# 进行预测并统计正确率
# X = np.matrix(X)
# theta1 = np.matrix(np.reshape(fmin.x[:hidden_size * (input_size + 1)], (hidden_size, (input_size + 1))))
# theta2 = np.matrix(np.reshape(fmin.x[hidden_size * (input_size + 1):], (num_labels, (hidden_size + 1))))
#
# a1, z2, a2, z3, h = forward_propagate(X, theta1, theta2)
# y_pred = np.array(np.argmax(h, axis=1) + 1)
# print(y_pred)
#
# correct = [1 if a == b else 0 for (a, b) in zip(y_pred, y)]
# accuracy = (sum(map(int, correct)) / float(len(correct)))
# print ('accuracy = {0}%'.format(accuracy * 100))