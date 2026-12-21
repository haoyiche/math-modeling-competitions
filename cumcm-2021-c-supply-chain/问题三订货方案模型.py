import numpy as np
import geatpy as ea
import time
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

pre_A = []
pre_C = []
now_A = []
now_C = []

cost_pre = []
cost_now = []

x_A_pred_list = pd.read_excel('P2-2A结果.xlsx',index = False).to_numpy()
x_C_pred_list = pd.read_excel('P2-2C结果.xlse',index = False).to_numpy()
select_info = pd.read_excel('P2-1优化结果.xlsx')
select_A_ID = select_info[select_info['材料分类'] == 'A']['供应商ID']
select_B_ID = select_info[select_info['材料分类'] == 'B']['供应商ID']
select_C_ID = select_info[select_info['材料分类'] == 'C']['供应商ID']

select_suppliers = pd.unique(select_info['供应商ID'])

num_of_a = select_A_ID.shape[0]
num_of_b = select_B_ID.shape[0]
num_of_c = select_C_ID.shape[0]


file0 = pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name=0)
file1 = pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name=1)

order_volume =  file0[file0['供应商ID'].isin(select_suppliers)].iloc[:,2:]
supply_volume = file1[file1['供应商ID'].isin(select_suppliers)].iloc[:,2:]
error_df = (supply_volume - order_volume)/order_volume


def get_range_list(type_,week_i = 1):
    df = select_info[select_info['材料分类'] == type_].iloc[:,2:]
    min_ = df.iloc[:,np.arange(week_i - 1,240,24)].min(axis = 1)
    max_ = df.iloc[:,np.arange(week_i - 1,240,24)].max(axis = 1)
    if type == 'A':
        range_ = list(zip(min_,max_*1.5))
    elif type == 'C':
        range_ = list(zip(min_,max_*0.9))
    range_ = [[i[0],i[1] + 1] for i in range_]
    return range_


def aimfunc(Phen,V_a,V_c,CV,NIND):
    global week_i,x_A_pred_list,x_C_pred_list
    global V_a2_previous,V_c2_previous
    global C_trans,C_store

    def error_pred(z,type_):
        err = -1e-4
        err *= z
        return err

    z_a = Phen[:,:num_of_a]
    z_c = Phen[:,:num_of_c]

    errorA = error_pred(z_a,'A')
    errorC = error_pred(z_c,'C')
    x_a = (z_a + errorA) #/0.6
    x_c = (z_c + errorC) #/0.6
    x = np.hstack([x_a,x_c])

    # constraint 4
    E_a,E_c = (2.82 * 1e4 * 1/8),(2.82 * 1e4 * 1/8)

    # 2~3
    V_a2_ = V_a - E_a/0.6 + x_a.sum(axis = 1)
    V_c2_ = V_c - E_c/0.72 + x_c.sum(axis = 1)

    V_a2 = x_a.sum(axis = 1)
    V_c2 = x_c.sum(axis = 1)

    f = C_trans * x.sum(axis=1) + C_store * (V_a2 + V_c2)
    f = f.reshape(-1,1)

    #1
    CV1 = np.abs((V_a2/0.6 + V_c2 / 0.72) - (V_a2_previous / 0.6 + V_c2_previous/0.72))
    CV1 = CV1.reshape(-1,1)
    return [f,CV1,V_a2_,V_c2_]

def run_algorithm(week_i,NIND = 1000):
    global V_a2_previous,V_c2_previous
    global V_a2_previous_list,V_c2_previous_list
    global C_trans,C_store

    V_a2_previous,V_c2_previous = V_a2_previous_list[week_i-1],V_c2_previous_list[week_i-1]

    """======================设置变量=============================="""
    tol_num = num_of_a+num_of_c
    z_a = get_range_list('A',week_i)
    z_c = get_range_list('C',week_i)

    B = [[1,1]] * tol_num #第一个决策变量边界
    D = [1,] * tol_num
    ranges = np.vstack([z_a,z_c]).T#生成自变量的范围使得第一行的决策变量为上界，第二行的决策变量为下界
    borders = np.vstack(B).T
    varTypes = np.array(D)  #决策变量的类型，0表示连续，1表示离散
    """==================染色体编码设置========================"""
    Encoding = 'BG'#c采用二进制格雷编码
    codes = [0,] * tol_num #决策变量的编码方式，设置两个0表示两个决策变量均使用二进制编码
    precisions = [5,] * tol_num #决策变量的编码精度，表示二进制编码后能表示的决策变量的精度和可达到的小数点后六位
    scales = [0,]*tol_num#0表示采用算术刻度，1表示采用对数刻度
    FieldD = ea.crtfld(Encoding,varTypes,ranges,borders,precisions,codes,scales)#调用函数创建编码矩阵
    """===================遗传算法参数设置======================="""
    NIND = 1000#遗传个体数目
    MAXGEN = 300 #最大遗传代数
    maxormins = [1]#列表元素1则表示对应的目标函数是最小化，元素为-1则表示对应的目标函数是最大化
    maxormins = np.array(maxormins)
    selectStyle = 'rws'#采用轮盘赌选择
    recStyle = 'xovdp'#采用两点交叉
    mutStyle = 'mutbin'#采用二进制染色体变异算子
    Lind = int(np.sum(FieldD[0,:]))#计算染色体长度
    pc = 0.5#交叉概率
    pm = 1/Lind#变异概率
    obj_trace = np.zeros((MAXGEN,2))#定义目标函数的数值记录器
    var_trace = np.zeros((MAXGEN,Lind))#染色体记录器，记录历代最优个体的染色体
    """=====================开始遗传算法进化======================"""
    strat_time = time.time()
    Chrom = ea.crtpc(Encoding,NIND,FieldD)#生成种群染色体矩阵
    variable = ea.bs2ri(Chrom,FieldD)#对初始种群进行编码
    CV = np.zeros((NIND,1))#初始化一个CV矩阵，（此时因为未搞定个体是否满足约束条件，因此初始化元素为，0暂认为所有个体均为可行解个体）
    V_a = V_a2_previous_list[-1]
    # V_b = V_b_list[-1]
    V_c = V_c2_previous_list[-1]
    Objv,CV,V_a_new,V_c_new = aimfunc(variable,V_a,V_c,CV,NIND)#计算初始种群个体的目标函数值
    FitnV = ea.ranking(Objv,CV,maxormins)#根据目标函数大小分配适应度值
    best_ind = np.argmax(FitnV)#计算当代个体的最优序号
    #开始进化
    for gen in tqdm(range(MAXGEN)):
        SelCh = Chrom[ea.selecting(selectStyle,FitnV,NIND-1),:]#选择
        SelCh = ea.recombin(recStyle,SelCh,pc)#重组
        SelCh = ea.mutate(mutStyle,Encoding,SelCh,pm)#变异
        #把父代精英个体与子代的染色体进行合并，得到新一代种群
        Chrom = np.vstack([Chrom[best_ind,:],SelCh])
        Phen = ea.bs2ri(Chrom,FieldD) #对种群进行解码
        Objv,CV,V_a_new,V_c_new= aimfunc(Phen, V_a, V_c, CV, NIND)#求种群个体数目的函数值
        FitnV = ea.ranking(Objv,CV,maxormins)
        #记录
        best_ind = np.argmax(FitnV)#计算当前最优个体的序号
        obj_trace[gen,0] = np.sum(Objv)/Objv.shape[0]#记录当代种群的目标函数的均值
        obj_trace[gen,1] = Objv[best_ind]#记录当代种群最优个体目标函数值
        var_trace[gen:] = Chrom[best_ind,:]#记录当代最优个体的染色体
    #进化完成
    end_time = time.time()
    ea.trcplot(obj_trace,[['种群个体目标函数值','种群最优个体目标函数值']])#绘制图像

    """==================输出结果======================"""
    best_gen = np.argmax(obj_trace[:,[1]])
    x_sum = x_A_pred_list[week_i - 1,:].sum() + x_C_pred_list[week_i - 1,:].sum()
    cost_previous = C_trans * x_sum + C_store * (V_a2_previous + V_c2_previous)[best_gen]
    print('调整前转运，仓储成本：',cost_previous)
    print('调整后转运，仓储成本：',obj_trace[best_gen,1])
    cost_pre.append(cost_previous)


    cost_now.append(obj_trace[best_gen,1])
    variable = ea.bs2ri(var_trace[[best_gen],:],FieldD)
    V_a_new = variable[0,:num_of_a].copy()
    V_c_new = variable[0,num_of_a:].copy()
    V_tol_list = []
    V_tol = (V_a_new.sum() + V_c_new.sum())
    V_tol_list.append(V_tol)
    O_prepare = (V_a_new.sum()/0.6 + V_c_new.sum()/0.72)
    O_prepare_list = []
    O_prepare_list.append(O_prepare)

    print('库存总量:',V_tol)
    print('原A,C预备产能:',(V_a2_previous/0.6 + V_c2_previous / 0.72)[best_gen])
    print('预备产能:',O_prepare)
    print("用时:",end_time - strat_time,'秒')

    V_a2_previous_list.append(V_a_new)
    V_c2_previous_list.append(V_c_new)
    return [variable,V_a2_previous_list,V_c2_previous_list]

def plot_pie(week_i,variable,df_A_all,df_C_all):
    global pre_A,pre_C,now_A,now_C
    tol_V = (variable[0,:num_of_a].sum(),\
             variable[0,num_of_a:].sum())
    print(f'调整前-原材料A在第{week_i}周订单量总额{x_A_pred_list.sum(axis = 1)[week_i-1]}\n'
          f'调整前-原材料C在第{week_i}周订单总额{x_C_pred_list.sum(axis = 1)[week_i-1]}\n'
          f'调整前-原材料第{week_i}周订单总额:{x_A_pred_list.sum(axis = 1)[week_i-1] + x_C_pred_list.sum(axis = 1)[week_i-1]}'
          )

    print()

    print(f'原材料A在第{week_i}周订单量总额:{tol_V[0]}\n'
          f'原材料C在第{week_i}周订单量总额:{tol_V[1]}\n'
          f'原材料在第{week_i}周订单量总额:{sum(tol_V)}')

    pre_A.append(x_A_pred_list.sum(axis = 1)[week_i - 1])
    pre_C.append(x_C_pred_list.sum(axis = 1)[week_i - 1])

    now_A.append(tol_V[0])
    now_C.append(tol_V[1])

    fig = plt.figure(dpi=400)

    explode = (0.04,) * num_of_a
    labels = select_A_ID

    plt.pie(variable[0, :num_of_a], explode=explode, labels=labels, autopct='%1.1f%%')
    plt.title(f'原材料A在第{week_i}周订单比例')
    # plt.savefig(f'./img/P2-2-Aweek{week_i}.png')
    plt.show()


    fig = plt.figure(dpi = 400)

    explode = (0.04,) * num_of_c
    labels = select_C_ID

    plt.pie(variable[0,:num_of_c],explode = explode,labels = labels,autopct='%1.1f%%')
    plt.title(f'原材料C在第{week_i}周订单比例')
    plt.savefig(f'./img/P2-2-Cweek{week_i}.png')
    #plt.show


    df_A  = pd.DataFrame(dict(zip(select_A_ID,variable[0,:num_of_a])),index=[f'Week{week_i}'])
    df_C = pd.DataFrame(dict(zip(select_C_ID,variable[0,num_of_a:])),index=[f'Week{week_i}'])

    df_A_all = pd.concat([df_A_all,df_A])
    df_C_all = pd.concat([df_C_all,df_C])

    return df_A_all,df_C_all

NIND = 1000
V_a_init = np.tile(np.array(1.88*1e4),NIND)/0.6
V_c_init = np.tile(np.array(1.88*1e4),NIND)/0.72
V_a2_previous_list,V_c2_previous_list = [V_a_init],[V_c_init]


for i in range(24):
    V_a2_ = np.tile(np.sum(x_A_pred_list[i,:]),NIND)
    V_c2_ = np.tile(np.sum(x_C_pred_list[i,:]),NIND)
    V_a2_previous_list.append(V_a2_)
    V_c2_previous_list.append(V_c2_)

V_a2_previous_list = np.array(V_a2_previous_list)[1:]
V_c2_previous_list = np.array(V_c2_previous_list)[1:]

df_A_all = pd.DataFrame([[]] * len(select_A_ID), index=select_A_ID).T
df_C_all = pd.DataFrame([[]] * len(select_C_ID), index=select_C_ID).T

for week_i in range(1,25):
    variable,V_a_list,V_c_list = run_algorithm(V_a2_previous_list,V_c2_previous_list,week_i)
    df_A_all,df_C_all = plot_pie(week_i,variable,df_A_all,df_C_all)

df_A_all.to_excel('P3-1A结果2.xlsx',index=False)
df_C_all.to_excel('P3-1C结果2.xlsx',index=False)

result = pd.DataFrame({
    'A订单前（立方米）':np.array(pre_A),
    'A订单后（立方米）':np.array(now_A),
    'C订单前（立方米）': np.array(pre_C),
    'C订单后（立方米）': np.array(now_C),
    '调整前转运、仓储成本（元）':np.array(cost_pre)*1e3,
    '调整后转运、仓储成本（元）':np.array(cost_now)*1e3},
index = df_A_all.index)

result.to_excel('P3-1附加信息.xlsx')


df_all = pd.concat([df_A_all,df_C_all],axis=1)
df_all = df_all.sort_index()

output_df = pd.DataFrame([[]]*df_A_all.shape[0],index=df_A_all.index).T
x_B_pred_list = pd.read_excel('P2-2B结果.xlsx',index = False).T
x_B_pred_list.columns = output_df.columns
df_all = pd.concat([df_A_all,df_C_all],axis=1).T
df_all = df_all.sort_index()
output_df = pd.DataFrame([[]]*df_A_all.shape[0],index=df_A_all.index).T
x_B_pred_list = pd.read_excel('P2-2B结果.xlsx',index = False).T
x_B_pred_list.columns = output_df.columns


for i in range(1,403):
    index = 'S'+'0'*(3-len(str(i)))+str(i)
    if index in df_all.index:
        output_df = pd.concat([output_df,pd.DataFrame(df_all.loc[index,]).T])
    elif index in x_B_pred_list.index:
        output_df = pd.concat([output_df,pd.DataFrame(x_B_pred_list.loc[index,]).T])
    else:
        output_df = pd.concat([output_df,pd.DataFrame([[0]]*df_A_all.shape[0],index=df_A_all.index,columns= [index]).T])

output_df.to_excel('P3-1结果总和.xlsx')

