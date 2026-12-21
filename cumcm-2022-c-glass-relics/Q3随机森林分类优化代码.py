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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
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
print(df.shape)


#绘制类别统计柱状图
# sns.countplot(df['玻璃类型'])
# plt.show()

#构建数据集
X = df[features]
y = df['玻璃类型']
#进行数据集划分
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2
                                                 ,random_state=7)
print(X_train.shape,y_train.shape)

from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
# import pylab as plt
import time
print(X_train.shape,y_train.shape)
print(X_test.shape,y_test.shape)
print(y_train.value_counts())
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score  # 网格搜索，和交叉验证指标

scores = []
for i in range(1, 25, 1):
    rfc = RandomForestClassifier(n_estimators=i, random_state=200, n_jobs=-1)
    score = cross_val_score(rfc, X_train, y_train, cv=10, scoring='accuracy').mean()
    scores.append(score)
print("最大的值是:{}, n_estimators的取值是{}.".format(max(scores), scores.index(max(scores)) + 1))
plt.figure(figsize=[10, 5])
plt.plot(range(1, 25, 1), scores)
plt.title("n_estimators")
plt.legend()
# plt.show()


from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

startRF = time.perf_counter()
clf = RandomForestClassifier(n_estimators=1, random_state=200, n_jobs=-1)
clf.fit(X_train,y_train)
importances = list(clf.feature_importances_)
#转换格式
features_importances = [(feature,round(importance,2)) for feature,importance in zip(features,importances)]
#排序
features_importances = sorted(features_importances,key=lambda x:x[1],reverse=True)
#对应进行打印
[print('Variable: {:20} Importance: {}'.format(*pair)) for pair in features_importances]


# 绘制特征重要性图片
x_values = list(range(len(importances)))
#绘图
plt.bar(x_values,importances,orientation = 'vertical')
plt.xticks(x_values,features,rotation = 'vertical')
#图例
plt.ylabel('Importance')
plt.xlabel('Variable')
plt.title('Variable Importances')
# plt.show()

endRF = time.perf_counter()
print("RF所用时间：{:f}".format(startRF-endRF))
preds = clf.predict(X_test)
endRFc = time.perf_counter()
print("RF测试所用时间：{:f}".format(endRF-endRFc))
print('The New point 1 predict class:\n',preds)
print("RF")
ann_cm = confusion_matrix(y_test, preds)
ann_acc = round(accuracy_score(preds,y_test) * 100, 2)
print(ann_cm)
print(ann_acc,'%')
print(classification_report(preds,y_test))
startRF = time.perf_counter()
clf = RandomForestClassifier(n_estimators=14, random_state=200, n_jobs=-1)
clf.fit(X_train,y_train)
endRF = time.perf_counter()
print("RF所用时间：{:f}".format(startRF-endRF))
preds = clf.predict(X_test)
endRFc = time.perf_counter()
print("RF测试所用时间：{:f}".format(endRF-endRFc))
print('The New point 1 predict class:\n',preds)
print("RF")
ann_cm = confusion_matrix(y_test, preds)
ann_acc = round(accuracy_score(preds,y_test) * 100, 2)

print(ann_cm)
print(ann_acc,'%')
print(classification_report(preds,y_test))


#经过对分类器数量优化后取得了一个较好的效果，所以不再继续进行优化


#灵敏度分析
#1、学习曲线的绘制
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier as RFC
from sklearn.tree import DecisionTreeClassifier as DTC
from sklearn.linear_model import LogisticRegression as LR
from sklearn.datasets import load_digits
from sklearn.model_selection import learning_curve #画学习曲线的类
from sklearn.model_selection import ShuffleSplit #设定交叉验证模式的类
from time import time
import datetime

def plot_learning_curve(estimator,title, X, y,
                        ax, #选择子图
                        ylim=None, #设置纵坐标的取值范围
                        cv=None, #交叉验证
                        n_jobs=None #设定索要使用的线程
                       ):
    train_sizes, train_scores, test_scores = learning_curve(estimator, X, y
                                                            ,cv=cv,n_jobs=n_jobs)
    #train_sizes 每次分训练集和测试集建模之后，训练集上的样本数量
    #train_scores 训练集上的分数
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Score")
    ax.grid() #显示网格作为背景，不是必须
    ax.plot(train_sizes, np.mean(train_scores, axis=1), 'o-'
            , color="r",label="Training score")
    ax.plot(train_sizes, np.mean(test_scores, axis=1), 'o-'
            , color="g",label="Test score")
    ax.legend(loc="best")
    return ax



title = ["n_estimators=7",'n_estimators=13']
model = [RFC(n_estimators=7),RFC(n_estimators=13)]
cv = ShuffleSplit(n_splits=50, test_size=0.2, random_state=0) #n_splits把数据分为多少份,20% * 50 份的数据会被作为测试集

fig, axes = plt.subplots(1,2,figsize=(30,6))
for ind, title_, estimator in zip(range(len(title)),title,model):
    times = time()
    plot_learning_curve(estimator, title_, X, y,
                        ax=axes[ind], ylim = [0.7, 1.05],n_jobs=-1, cv=cv)
    print("{}:{}".format(title_,datetime.datetime.fromtimestamp(time()-times).strftime("%M:%S:%f")))
# plt.show()



title = ["n_estimators=1","n_estimators=5"]
model = [RFC(n_estimators=1),RFC(n_estimators=5)]
cv = ShuffleSplit(n_splits=50, test_size=0.2, random_state=0) #n_splits把数据分为多少份,20% * 50 份的数据会被作为测试集

fig, axes = plt.subplots(1,2,figsize=(30,6))
for ind, title_, estimator in zip(range(len(title)),title,model):
    times = time()
    plot_learning_curve(estimator, title_, X, y,
                        ax=axes[ind], ylim = [0.7, 1.05],n_jobs=-1, cv=cv)
    print("{}:{}".format(title_,datetime.datetime.fromtimestamp(time()-times).strftime("%M:%S:%f")))

# plt.show()

title = ["n_estimators=13","n_estimators=15"]
model = [RFC(n_estimators=13),RFC(n_estimators=15)]
cv = ShuffleSplit(n_splits=50, test_size=0.2, random_state=0) #n_splits把数据分为多少份,20% * 50 份的数据会被作为测试集

fig, axes = plt.subplots(1,2,figsize=(30,6))
for ind, title_, estimator in zip(range(len(title)),title,model):
    times = time()
    plot_learning_curve(estimator, title_, X, y,
                        ax=axes[ind], ylim = [0.7, 1.05],n_jobs=-1, cv=cv)
    print("{}:{}".format(title_,datetime.datetime.fromtimestamp(time()-times).strftime("%M:%S:%f")))

plt.show()

#进行预测
#导入数据
data = pd.read_excel('表单三清洗后未归一化结果.xlsx')
print(data)
df = data.drop('文物编号',axis = 1)
print(df)
pred = clf.predict(df)
print(pred)








