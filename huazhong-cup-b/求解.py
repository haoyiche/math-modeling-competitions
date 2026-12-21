import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV

data = pd.read_excel('train.xlsx')
data2 = pd.read_excel('test.xlsx')
X = data.drop(['时间','成交量'],axis = 1)
X2 = data2.drop(['时间','成交量'],axis = 1)
# cluo = ['开盘价','收盘价','最高价',	'最低价','成交额','VMA','美国:美元兑人民币','VMACD','成交金额:上证综合指数','美国:欧元兑美元','恒生指数','互联网电商','标准普尔500指数','意大利MIB指数','深市:股票:流通市值','法国巴黎CAC40指数','沪市:股票:流通市值','美国证交所','伦敦金融时报100指数','数字孪生','快手概念']
cluo = ['开盘价','收盘价','最高价',	'最低价','成交额','VMA','美国:美元兑人民币','VMACD','成交金额:上证综合指数','美国:欧元兑美元','恒生指数','互联网电商','成交量:上证综合指数','俄罗斯RTS指数','EXPMA','MA','BBI','BOLL','创业板指数','KDJ','BIAS','RSI',
'沪深300指数','OBV','MTM','深证成份指数','深证综合指数',
'道琼斯工业平均指数',
'数字媒体',
'中证500指数',
'ARBR',
'上证A股指数',
'上证综合指数',
'互联网',
'标准普尔500指数',
'意大利MIB指数',
'深市:股票:流通市值',
'法国巴黎CAC40指数',
'沪市:股票:流通市值',
'美国证交所',
'伦敦金融时报100指数',
'数字孪生',
'快手概念']
X = X[cluo]
X2 = X2[cluo]
y = data['成交量']
y2 = data2['成交量']
# print(X)
# print(y)
X = np.array(X)
y = np.array(y)
X2 = np.array(X2)
y2 = np.array(y2)
print(X)
from sklearn.preprocessing import MinMaxScaler
mms = MinMaxScaler()
X = mms.fit_transform(X)
mms2 = MinMaxScaler()
X2 = mms2.fit_transform(X2)
# y = (y-np.mean(y))/np.std(y)
# y2 = (y2-np.mean(y2))/np.std(y2)
y_sca = ((y-np.min(y))/(np.max(y)-np.min(y)))
y2_sca = ((y2-np.min(y2))/(np.max(y2)-np.min(y2)))
print(y)


rf =RandomForestRegressor(bootstrap=True, criterion='mse',
                      max_depth=200, max_features='auto',
                      min_samples_split=14,
                      n_estimators=200, )


rf.fit(X,y_sca)

y_pre = rf.predict(X2)
print(y_pre)

from sklearn.metrics import r2_score, mean_squared_error

print(r2_score(y2_sca, y_pre))
print(mean_squared_error(y2_sca, y_pre))
y_pre_rea = y_pre*((np.max(y2)-np.min(y2)))+np.min(y2)
print(y_pre_rea)
print(mean_squared_error(y2, y_pre_rea))
# y_pre_rea = pd.DataFrame(y_pre_rea)
# print(y_pre_rea.shape)
# random_forest_hp_range_2={'n_estimators':[60,100,200],
#                           'max_features':[12,13],
#                           'max_depth':[350,400,450],
#                           'min_samples_split':[2,3] # Greater than 1
#                           # 'min_samples_leaf':[1,2]
#                           # 'bootstrap':bootstrap_range
#                           }
# random_forest_model_test_2_base=RandomForestRegressor()
# random_forest_model_test_2_random=GridSearchCV(estimator=random_forest_model_test_2_base,
#                                                param_grid=random_forest_hp_range_2,
#                                                cv=3,
#                                                verbose=1,
#                                                n_jobs=-1)
# random_forest_model_test_2_random.fit(X,y)
#
# best_hp_now_2=random_forest_model_test_2_random.best_params_
# print(best_hp_now_2)


# y_pre_rea.to_excel("预测拟合值假.xlsx")

from sklearn.ensemble import GradientBoostingRegressor
import matplotlib.pyplot as plt

# data = pd.read_excel('train.xlsx')
# data2 = pd.read_excel('test.xlsx')
# X = data.drop(['时间','成交量'],axis = 1)
# X2 = data2.drop(['时间','成交量'],axis = 1)
# cluo = ['开盘价','收盘价','最高价',	'最低价','成交额','VMA','美国:美元兑人民币','VMACD','成交金额:上证综合指数','美国:欧元兑美元','恒生指数','互联网电商','标准普尔500指数','意大利MIB指数','深市:股票:流通市值','法国巴黎CAC40指数','沪市:股票:流通市值','美国证交所','伦敦金融时报100指数','数字孪生','快手概念']
# X = X[cluo]
# X2 = X2[cluo]
# y = data['成交量']
# y2 = data2['成交量']
# # print(X)
# # print(y)
# X = np.array(X)
# y = np.array(y)
# X2 = np.array(X2)
# y2 = np.array(y2)
# print(X)
# from sklearn.preprocessing import MinMaxScaler
# mms = MinMaxScaler()
# X = mms.fit_transform(X)
# mms2 = MinMaxScaler()
# X2 = mms2.fit_transform(X2)
# # y = (y-np.mean(y))/np.std(y)
# # y2 = (y2-np.mean(y2))/np.std(y2)
# y_sca = ((y-np.min(y))/(np.max(y)-np.min(y)))
# y2_sca = ((y2-np.min(y2))/(np.max(y2)-np.min(y2)))
# print(y)
#
#
# rf = GradientBoostingRegressor()
# rf.fit(X,y_sca)
#
# y_pre = rf.predict(X2)
# print(y_pre)
#
# from sklearn.metrics import r2_score
# print(r2_score(y2_sca, y_pre))
#
# y_rea = y_pre*((np.max(y2)-np.min(y2)))+np.min(y2)
# print(y_rea)

# data = pd.read_excel('train.xlsx')
# data2 = pd.read_excel('test.xlsx')
# X = data.drop(['时间','收盘价'],axis = 1)
# X2 = data2.drop(['时间','收盘价'],axis = 1)
# # cluo = ['开盘价','收盘价','最高价',	'最低价','成交额','VMA','美国:美元兑人民币','VMACD','成交金额:上证综合指数','美国:欧元兑美元','恒生指数','互联网电商','标准普尔500指数','意大利MIB指数','深市:股票:流通市值','法国巴黎CAC40指数','沪市:股票:流通市值','美国证交所','伦敦金融时报100指数','数字孪生','快手概念']
# cluo = ['开盘价','成交量','最高价',	'最低价','成交额','EXPMA'
# 'MA',
# 'BBI',
# 'OBV',
# '深证成份指数',
# '创业板指数',
# 'MACD',
# 'DMA',
# 'BOLL',
# '数字媒体',
# '沪深300指数',
# '互联网',
# '深证综合指数',
# 'VMA',
# 'KDJ',
# 'RSI',
# '互联网电商',
# 'BIAS',
# '美国:美元兑人民币',
# '上证50指数',
# 'VMACD',
# '成交金额:上证综合指数',
# 'MTM',
# 'ARBR',
# '恒生指数',
# '美国:欧元兑美元',
# '纳斯达克综合指数',
# '道琼斯工业平均指数',
# '成交量:上证综合指数',
# '深市:股票:流通市值',
# '标准普尔500指数',
# '中证500指数',
# '数字孪生',
# '上证A股指数',
# '上证综合指数',
# '快手概念',
# '法国巴黎CAC40指数',
# '东京日经225指数',
# '沪市:股票:流通市值',
# '俄罗斯RTS指数',
# '荷兰AEX指数',
# '意大利MIB指数',
# '伦敦金融时报100指数',
# '美国证交所'
# ]
# X = X[cluo]
# X2 = X2[cluo]
# y = data['收盘价']
# y2 = data2['收盘价']
# # print(X)
# # print(y)
# X = np.array(X)
# y = np.array(y)
# X2 = np.array(X2)
# y2 = np.array(y2)
# print(X)
# from sklearn.preprocessing import MinMaxScaler
# mms = MinMaxScaler()
# X = mms.fit_transform(X)
# mms2 = MinMaxScaler()
# X2 = mms2.fit_transform(X2)
# # y = (y-np.mean(y))/np.std(y)
# # y2 = (y2-np.mean(y2))/np.std(y2)
# y_sca = ((y-np.min(y))/(np.max(y)-np.min(y)))
# y2_sca = ((y2-np.min(y2))/(np.max(y2)-np.min(y2)))
# print(y)
#
#
# rf =RandomForestRegressor(bootstrap=True, criterion='mse',
#                       max_depth=200, max_features='auto',
#                       min_samples_split=14,
#                       n_estimators=200, )
# rf.fit(X,y_sca)
#
# y_pre = rf.predict(X2)
# print(y_pre)
#
# from sklearn.metrics import r2_score
# print(r2_score(y2_sca, y_pre))
#
# y_pre_rea = y_pre*((np.max(y2)-np.min(y2)))+np.min(y2)
# # print(y_pre_rea)
# y_pre_rea = pd.DataFrame(y_pre_rea)
# print(y_pre_rea.shape)
# print(y_pre_rea)