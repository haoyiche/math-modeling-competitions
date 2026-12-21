#导入各种所需要的包
import pandas as pd
import numpy as np
from sklearn.base import TransformerMixin
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import (FunctionTransformer, StandardScaler)
from scipy.stats import boxcox
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (train_test_split, KFold , StratifiedKFold,
                                     cross_val_score, GridSearchCV,
                                     learning_curve, validation_curve)
from collections import Counter
import warnings
from sklearn.base import BaseEstimator, TransformerMixin
from xgboost import (XGBClassifier, plot_importance)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

#到入所要进行训练的数据
df = pd.read_excel('Q2特征选择数据.xlsx')
features = df.columns[:-1].tolist()#将特征的标号转换到列表里,方便后续选取
print(df.shape)
print(features)

print(df.head(5))#显示前五行的内容
print(df.dtypes)


print(df.describe())#进行描述性统计
plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题
#开始进行数据清洗和分析
#对偏度进行可视化
# for fea in features:
#     piandu = df[fea].skew()# 边度大于0重尾偏左，偏度等于0呈正态分布
#     sns.displot(df[fea],kde = False,label='piandu = %.3f'%(piandu),bins = 30)
#     plt.legend(loc='best')
#     plt.savefig('./img/'+fea+'.png')
    # plt.show()


#进行数据清洗
def shujvqingxi(df):
    "选择出离群点,将离群点删除"
    out_indices = []
    for col in df.columns.tolist():#从特征名字中选择
        Q1 = np.percentile(df[col],25)#25%
        Q2 = np.percentile(df[col],75)#75%
        IQ = Q2 - Q1#计算IQR
        out_step = 1.5*IQ#设置上下限1.5倍的IQR
        out_list_col = df[(df[col]<Q1-out_step)|(df[col]>Q2+out_step)].index#进行步骤统计
        out_indices.extend(out_list_col)
    out_indices = Counter(out_indices)#计算类
    print(out_indices)
    mul_out = list(k for k,v in out_indices.items() if v>2)#计算输出列表
    print(mul_out)
    return mul_out

print('数据中有 %d 个目标 超过了2倍边界,可以认为是离群点' %(len(shujvqingxi(df[features]))))

#画出各个元素的箱线图
# plt.figure(figsize=(8,6))
# sns.boxplot(orient='v',data=df[features])#绘制箱线图
# plt.show()

#绘制绘制两两相关散点图
# plt.figure(figsize=(8,8))
# sns.pairplot(df[features],palette='coolwarm')
# plt.show()

#计算斯皮尔曼相关系数
# corr = df[features].corr('spearman')
# plt.figure(figsize=(16,16))
# sns.heatmap(corr, cbar = True,  square = True, annot=True, fmt= '.2f',annot_kws={'size': 15},
#            xticklabels= features, yticklabels= features, alpha = 0.7,   cmap= 'coolwarm')
# plt.show()

#将离群点进行删除
outlier_indices = shujvqingxi(df[features])
df = df.drop(outlier_indices).reset_index(drop=True)
df.to_excel('删除点后的数据.xlsx')
print(df.shape)

#再进行偏度的图像的绘制
#对偏度进行可视化
# for fea in features:
#     piandu = df[fea].skew()# 边度大于0重尾偏左，偏度等于0呈正态分布
#     sns.displot(df[fea],kde = False,label='piandu = %.3f'%(piandu),bins = 30)
#     plt.legend(loc='best')
#     plt.savefig('./img1/'+fea+'.png')
    # plt.show()

#绘制类别统计柱状图
# sns.countplot(df['玻璃类型'])
# plt.show()

#构建数据集
X = df[features]
y = df['玻璃类型']
#进行数据集划分
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=7)


#机械能数据处理
# fea_boxcox = []
# for fea in features:
#     bc_tran,_ = boxcox(df[fea]+1) #使得值大于0,并使用boxcox进行数据正态化
#     fea_boxcox.append(bc_tran)
# fea_boxcox = np.column_stack(fea_boxcox)
# df2 = pd.DataFrame(data=fea_boxcox,columns=features)
# df2['玻璃类型'] = df['玻璃类型']
#
# print(df2.describe())

#画出进行数据正态化后的结果

# for fea in features:
#     fig,ax = plt.subplots(1,2,figsize = (7,3.5))
#     ax[0].hist(df[fea], color='blue', bins=30, alpha=0.3, label='Skew = %s' %(str(round(df[fea].skew(),3))) )
#     ax[0].set_title(str(fea))
#     ax[0].legend(loc=0)
#     ax[1].hist(df2[fea], color='red', bins=30, alpha=0.3, label='Skew = %s' %(str(round(df2[fea].skew(),3))) )
#     ax[1].set_title(str(fea)+' after a Box-Cox transformation')
#     ax[1].legend(loc=0)
#     plt.savefig('./进行正态化前后偏度比较/'+fea+'.png')#将得到的结果进行保存

# for fea in features:
#     delta = np.abs( df2[fea].skew() / df[fea].skew() )
#     #看看变化后的偏度值是否减小,完成数据预处理
#     if delta < 1.0 :
#         print('特征 %s 的偏度在正态化后变小了' %(fea))
#     else:
#         print('特征 %s 的偏度在正态化后变大了,正态化效果不佳'  %(fea))


#利用XGBoost进行分类
# pca = PCA(random_state = 7)
# pca.fit(X_train)
# var_exp = pca.explained_variance_ratio_
# cum_var_exp = np.cumsum(var_exp)
# plt.figure(figsize=(8,6))
# plt.bar(range(1,len(cum_var_exp)+1), var_exp, align= 'center', label= 'individual variance explained', \
#        alpha = 0.7)
# plt.step(range(1,len(cum_var_exp)+1), cum_var_exp, where = 'mid' , label= 'cumulative variance explained', \
#         color= 'red')
# plt.ylabel('Explained variance ratio')
# plt.xlabel('Principal components')
# plt.xticks(np.arange(1,len(var_exp)+1,1))
# plt.legend(loc='center right')
# plt.show()

#
# for i, sum in enumerate(cum_var_exp):
#     print("PC" + str(i+1), "Cumulative variance: %.3f" %(cum_var_exp[i]*100))

# n_components = 7
# pipelines = []
# n_estimators = 200
#
# pipelines.append( ('SVC',
#                    Pipeline([
#                               ('sc', StandardScaler()),
# #                               ('pca', PCA(n_components = n_components, random_state=seed ) ),
#                              ('SVC', SVC(random_state=7))]) ) )
#
#
# pipelines.append(('KNN',
#                   Pipeline([
#                               ('sc', StandardScaler()),
# #                             ('pca', PCA(n_components = n_components, random_state=seed ) ),
#                             ('KNN', KNeighborsClassifier()) ])))
# pipelines.append( ('RF',
#                    Pipeline([
#                               ('sc', StandardScaler()),
# #                              ('pca', PCA(n_components = n_components, random_state=seed ) ),
#                              ('RF', RandomForestClassifier(random_state=7, n_estimators=n_estimators)) ]) ))
#
#
# pipelines.append( ('Ada',
#                    Pipeline([
#                               ('sc', StandardScaler()),
# #                              ('pca', PCA(n_components = n_components, random_state=seed ) ),
#                     ('Ada', AdaBoostClassifier(random_state=7,  n_estimators=n_estimators)) ]) ))
#
# pipelines.append( ('ET',
#                    Pipeline([
#                               ('sc', StandardScaler()),
# #                              ('pca', PCA(n_components = n_components, random_state=seed ) ),
#                              ('ET', ExtraTreesClassifier(random_state=7, n_estimators=n_estimators)) ]) ))
# pipelines.append( ('GB',
#                    Pipeline([
#                              ('sc', StandardScaler()),
# #                             ('pca', PCA(n_components = n_components, random_state=seed ) ),
#                              ('GB', GradientBoostingClassifier(random_state=7)) ]) ))
#
# pipelines.append( ('LR',
#                    Pipeline([
#                               ('sc', StandardScaler()),
# #                               ('pca', PCA(n_components = n_components, random_state=seed ) ),
#                              ('LR', LogisticRegression(random_state=7)) ]) ))
#
# results, names, times  = [], [] , []
# num_folds = 10
# scoring = 'accuracy'
#
# for name, model in pipelines:
#     kfold = StratifiedKFold(n_splits=num_folds,)
#     cv_results = cross_val_score(model, X_train, y_train, cv=kfold, scoring = scoring,
#                                 n_jobs=-1)
#     results.append(cv_results)
#     names.append(name)
#     msg = "%s: %f (+/- %f) performed" % (name, 100*cv_results.mean(),
#                                                       100*cv_results.std())
#     print(msg)
#
# fig = plt.figure(figsize=(12,8))
# fig.suptitle("Algorithms comparison")
# ax = fig.add_subplot(1,1,1)
# plt.boxplot(results)
# ax.set_xticklabels(names)
# plt.show()
#
#
# pipe_rfc = Pipeline([
#                       ('scl', StandardScaler()),
#                     ('rfc', RandomForestClassifier(random_state=7, n_jobs=-1) )])
#
#
# param_grid_rfc =  [ {
#     'rfc__n_estimators': [i for i in range(100,1000,50)],
#     'rfc__max_features':[0.05 , 0.1],
#     'rfc__max_depth': [None, 5],
#     'rfc__min_samples_split': [0.005, 0.01],
#     }]
#
# kfold = StratifiedKFold(n_splits=num_folds)
# grid_rfc = GridSearchCV(pipe_rfc, param_grid= param_grid_rfc, cv=kfold, scoring=scoring, verbose= 1, n_jobs=-1)
#
#
# grid_rfc = grid_rfc.fit(X_train, y_train)
#
#
# print('-------Best score----------')
# print(grid_rfc.best_score_ * 100.0)
# print('-------Best params----------')
# print(grid_rfc.best_params_)
#
#
# def plot_learning_curve(train_sizes, train_scores, test_scores, title, alpha=0.1):
#     train_mean = np.mean(train_scores, axis=1)
#     train_std = np.std(train_scores, axis=1)
#     test_mean = np.mean(test_scores, axis=1)
#     test_std = np.std(test_scores, axis=1)
#     plt.plot(train_sizes, train_mean, label='train score', color='blue', marker='o')
#     plt.fill_between(train_sizes, train_mean + train_std,
#                      train_mean - train_std, color='blue', alpha=alpha)
#     plt.plot(train_sizes, test_mean, label='test score', color='red', marker='o')
#     plt.fill_between(train_sizes, test_mean + test_std, test_mean - test_std, color='red', alpha=alpha)
#     plt.title(title)
#     plt.xlabel('Number of training points')
#     plt.ylabel('Accuracy')
#     plt.grid(ls='--')
#     plt.legend(loc='best')
#     plt.show()
#
#
# def plot_validation_curve(param_range, train_scores, test_scores, title, alpha=0.1):
#     train_mean = np.mean(train_scores, axis=1)
#     train_std = np.std(train_scores, axis=1)
#     test_mean = np.mean(test_scores, axis=1)
#     test_std = np.std(test_scores, axis=1)
#     plt.plot(param_range, train_mean, label='train score', color='blue', marker='o')
#     plt.fill_between(param_range, train_mean + train_std,
#                      train_mean - train_std, color='blue', alpha=alpha)
#     plt.plot(param_range, test_mean, label='test score', color='red', marker='o')
#     plt.fill_between(param_range, test_mean + test_std, test_mean - test_std, color='red', alpha=alpha)
#     plt.title(title)
#     plt.grid(ls='--')
#     plt.xlabel('Parameter value')
#     plt.ylabel('Accuracy')
#     plt.legend(loc='best')
#     plt.show()
#
# plt.figure(figsize=(9,6))
#
# train_sizes, train_scores, test_scores = learning_curve(
#               estimator= grid_rfc.best_estimator_ , X= X_train, y = y_train,
#                 train_sizes=np.arange(0.1,1.1,0.1), cv= 10,  scoring='accuracy', n_jobs= - 1)
#
# plot_learning_curve(train_sizes, train_scores, test_scores, title='Learning curve for RFC')
fig,ax=plt.subplots(1,1,figsize=(6,6)) # 设置画布和子图
# train_sizes,train_scores,test_scores=learning_curve(RandomForestClassifier(n_estimators=50),X_train,y_train,cv=10,n_jobs=4)
# train_sizes,train_scores,test_scores=learning_curve(LogisticRegression(random_state=7),X_train,y_train,cv=10,n_jobs=4)
# train_sizes,train_scores,test_scores=learning_curve(GradientBoostingClassifier(random_state=7),X_train,y_train,cv=10,n_jobs=4)
train_sizes,train_scores,test_scores=learning_curve(ExtraTreesClassifier(random_state=7, n_estimators=100),X_train,y_train,cv=10,n_jobs=4)
# 设置分类器为随机森林，x，y，5折交叉验证，cpu同时运算为4个
ax.set_ylim((0.7,1.1)) # 设置子图的纵坐标的范围为（0.7~1.1）
ax.set_xlabel("training examples") # 设置子图的x轴名称
ax.set_ylabel("score")
ax.grid() # 画出网图
ax.plot(train_sizes,np.mean(train_scores,axis=1),'o-',color='r',label='train score')
# 画训练集数据分数，横坐标为用作训练的样本数，纵坐标为不同折下的训练分数的均值
ax.plot(train_sizes,np.mean(test_scores,axis=1),'o-',color='g',label='test score')
ax.legend(loc='best') # 设置图例
plt.title('随机森林学习曲线')
plt.grid()
plt.show()

