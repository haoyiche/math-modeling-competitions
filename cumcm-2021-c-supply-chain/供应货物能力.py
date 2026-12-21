import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题
select_suppliers = [
    'S140','S229','S361','S348','S151','S108','S395','S139','S340','S282','S308','S275','S329','S126','S131','S356','S268','S306','S307',
    'S352','S247','S284','S365','S031','S040','S364','S346','S294','S055','S338','S080','S218','S189','S086','S210','S074','S007','S273','S292'
]

####################导入数据###############
file0 = pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name=0)
file1 = pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name=1)
#########################################


for supplier in select_suppliers:
    plt.figure(figsize=(10,5),dpi=400)
    lw = 2
    X = np.tile(np.arange(1,25),(1,10)).T
    X_plot = np.linspace(1,24,24)
    y = np.array(file1[file1['供应商ID']==supplier].iloc[:,2:]).ravel()
    descrip = pd.DataFrame(np.array(file1[file1['供应商ID']==supplier].iloc[:,2:]).reshape(-1,24)).describe()
    y_mean = descrip.loc['mean',:]
    y_std = descrip.loc['std',:]
    plt.scatter(X,y,c='grey',label = 'data')
    plt.plot(X_plot,y_mean,color = 'darkorange',lw = lw,alpha = 0.9,label ='mean')
    plt.fill_between(X_plot,y_mean-1.*y_std,y_mean+1.*y_std,color = 'darkorange',alpha = 0.2)
    plt.xlabel('data')
    plt.ylabel('target')
    plt.title(f'供应商ID：{supplier}')
    plt.legend(loc = 'best',scatterpoints = 1,prop = {'size':8})
    plt.savefig(f'./img/供应商ID_{supplier}')
    plt.show()



