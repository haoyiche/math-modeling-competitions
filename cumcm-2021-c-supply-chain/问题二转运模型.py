import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import math
from scipy.stats import exponnorm
from fitter import Fitter

#对各转运商的损失率进行预估
data = pd.DataFrame(pd.read_excel('附件2 近5年8家转运商的相关数据.xlsx'))
a = np.array(data)
a = np.delete(a,0,axis=1)

loss = []
for j in range(8):
    f = Fitter(np.array(a[j].tolist()),distributions='exponnorm')
    f.fit()
    k = 1/(f.fitted_param['exponnorm'][0]*f.fitted_param['exponnorm'][2])
    count = 0
    tem = []
    while count< 24:
        r = exponnorm.rvs(k,size = 1)
        if r>0 and r<5:
            tem.append(float(r))
            count = count+1
        else:
            pass

    loss.append(tem)

nloss = np.array(loss).T.tolist()

#求解转运方案
rdata = pd.DataFrame(pd.read_excel('P2-2B.xlsx'))
sa = rdata.columns.tolist()

for j in range(24):
    d = {'序号':[1,2,3,4,5,6,7,8],'损失':nloss[j]}
    tem = pd.DataFrame(d).sort_values(by = '损失')
    d1 = pd.DataFrame({'商家':sa[0:12],'订单量':np.array(rdata)[j]}).sort_values(by = '订单量',ascending=[False])
    d2 = pd.DataFrame({'商家': sa[12:24], '订单量': np.array(rdata)[j][12:24]}).sort_values(by='订单量', ascending=[False])
    d3 = pd.DataFrame({'商家': sa[24:39], '订单量': np.array(rdata)[j]}).sort_values(by='订单量', ascending=[False])
    new = d1.append(d2)
    new = new.append(d3).reset_index(drop=True)
    count1 = 0
    tran = 0
    arr = []
    for i in range(39):
        if new['订单量'][i] == 0:
            arr.append(0)
        else:
            if new['订单量'][i] >6000:
                re = new['订单量'][i]-6000
                count1 = count1 + 1
                tran = 0
                arr.append(tem['序号'].tolist()[count1])
                if re>6000:
                    re = re - 6000
                    count1 = count1 +1
                    if re >6000:
                        count1 = count1 + 1
            else:
                tran = tran + new['订单量'][i]
                if tran <5500:
                    arr.append(tem['序号'].tolist()[count1])
                elif tran>6000:
                    count1  = count1 +1
                    tran = new['订单量'][i]
                    arr.append(tem['序号'].tolist()[count1])
                else :
                    tran = 0
                    arr.append(tem['序号'].tolist()[count1])
                    count1 = count1 + 1
    new['转运'] = arr
    if j == 0:
        result = new.copy()
    else:
        result = pd.merge(result,new,on='商家')
print(result)