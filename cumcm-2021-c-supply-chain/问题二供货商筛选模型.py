import numpy as np
import geatpy as ea
import time
import pandas as pd
import matplotlib.pyplot as plt

cost_dict = {
    'A':0.6,
    'B':0.66,
    'C':0.72
}

####################导入数据##################


data = pd.read_excel('第一问结果.xlsx')
cost_trans = pd.read_excel("附件2 近5年8家转运商的相关数据.xlsx")
supplier_id = data['供应商ID']
score = data['综合得分指数'].to_numpy()
pred_volume = data['平均供货量(供货总量/供货计数)'].to_numpy()

output_volume_list = []
for i in range(len(pred_volume)):
    output_volume = pred_volume[i] / cost_dict[data['材料分类'][i]]
    output_volume_list.append(output_volume)

output_volume_array = np.array(output_volume_list)
file1 = pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name='供应商的供货量（m³）')
######################构建问题2-1的模型#############################
def aimfunc(Y,CV,NIND):
    coef = 1
    cost = (cost_trans.mean()/100).mean()
    f = np.divide(Y.sum(axis = 1).reshape(-1,1),coef*(Y*np.tile(score,(NIND,1))).sum(axis = 1).reshape(-1,1))
    CV = -(Y * np.tile(output_volume_array * (1-cost),(NIND,1))).sum(axis = 1) + (np.ones((NIND))*2.82*1e4)
    CV = CV.reshape(-1,1)
    return [f,CV]
#
#########################遗传算法求解#######################
#########################变量设置##########################
X= [[0,1]]*50#决策变量范围
B= [[1,1]]*50 #决策变量边界，1表示包含边界范围
D = [1,]*50

ranges = np.vstack(X).T  # 生成自变量的范围使得第一行的决策变量为上界，第二行的决策变量为下界
borders = np.vstack(B).T
varTypes = np.array(D)  # 决策变量的类型，0表示连续，1表示离散
"""==================染色体编码设置========================"""
Encoding = 'BG'  # c采用二进制格雷编码
codes = [0, ] * 50 # 决策变量的编码方式，设置两个0表示两个决策变量均使用二进制编码
precisions = [4, ] * 50 # 决策变量的编码精度，表示二进制编码后能表示的决策变量的精度和可达到的小数点后六位
scales = [0, ] * 50  # 0表示采用算术刻度，1表示采用对数刻度
FieldD = ea.crtfld(Encoding, varTypes, ranges, borders, precisions, codes, scales)  # 调用函数创建编码矩阵
#
NIND = 100#遗传个体数目
MAXGEN = 200 #最大遗传代数
maxormins = [1]#列表元素1则表示对应的目标函数是最小化，元素为-1则表示对应的目标函数是最大化
maxormins = np.array(maxormins)
selectStyle = 'rws'#采用轮盘赌选择
recStyle = 'xovdp'#采用两点交叉
mutStyle = 'mutbin'#采用二进制染色体变异算子
Lind = int(np.sum(FieldD[0,:]))#计算染色体长度
pc = 0.7#交叉概率
pm = 1/Lind#变异概率
obj_trace = np.zeros((MAXGEN,2))#定义目标函数的数值记录器
var_trace = np.zeros((MAXGEN,Lind))#染色体记录器，记录历代最优个体的染色体

"""=====================开始遗传算法进化======================"""
strat_time = time.time()
Chrom = ea.crtpc(Encoding,NIND,FieldD)#生成种群染色体矩阵
variable = ea.bs2ri(Chrom,FieldD)#对初始种群进行编码
CV = np.zeros((NIND,1))#初始化一个CV矩阵，（此时因为未搞定个体是否满足约束条件，因此初始化元素为，0暂认为所有个体均为可行解个体）
Objv,CV = aimfunc(variable,CV,NIND)#计算初始种群个体的目标函数值
FitnV = ea.ranking(Objv,CV,maxormins)#根据目标函数大小分配适应度值
best_ind = np.argmax(FitnV)#计算当代个体的最优序号
#开始进化
for gen in range(MAXGEN):
    SelCh = Chrom[ea.selecting(selectStyle,FitnV,NIND-1),:]#选择
    SelCh = ea.recombin(recStyle,SelCh,pc)#重组
    SelCh = ea.mutate(mutStyle,Encoding,SelCh,pm)#变异
    #把父代精英个体与子代的染色体进行合并，得到新一代种群
    Chrom = np.vstack([Chrom[best_ind,:],SelCh])
    Phen = ea.bs2ri(Chrom,FieldD) #对种群进行解码
    Objv,CV = aimfunc(Phen,CV, NIND)#求种群个体数目的函数值
    FitnV = ea.ranking(Objv,CV,maxormins)
    #记录
    best_ind = np.argmax(FitnV)#计算当前最优个体的序号
    obj_trace[gen,0] = np.sum(Objv)/Objv.shape[0]#记录当代种群的目标函数的均值
    obj_trace[gen,1] = Objv[best_ind]#记录当代种群最优个体目标函数值
    var_trace[gen,:] = Chrom[best_ind,:]#记录当代最优个体的染色体
#进化完成
end_time = time.time()
fig = plt.figure(figsize=(10,20),dpi = 400)
ea.trcplot(obj_trace,[['种群个体目标函数值','种群最优个体目标函数值']])#绘制图像

best_gen = np.argmax(obj_trace[:,[1]])
print('最优解的目标函数值：',obj_trace[best_gen,1])
variable = ea.bs2ri(var_trace[[best_gen],:],FieldD)#解码得到最优表现型（即对应决策变量值）
print("最优解的决策变量为：")
material_dict = {'A':0,'B':0,'C':0}
for i in range(variable.shape[1]):
    if variable[0,i] == 1:
        print('x' + str(i) + '=',variable[0,i],'原材料类别：',data['材料分类'][i])
        material_dict[data['材料分类'][i]]+=1
print('共选择个数：'+str(variable[0,:].sum()))
print('用时:',end_time-strat_time,'秒')
print(material_dict)
####################模型2-1结果：选择39家供应商#########################
select_idx = [i for i in range(variable.shape[1]) if variable[0,i] ==  1]
select_suppliers = supplier_id[select_idx]
df_out = file1[file1['供应商ID'].isin(select_suppliers)].reset_index(drop=True)
# df_out.to_excel("P2-1优化结果.xlsx",index=False)
######################################
