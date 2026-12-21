import numpy as np
import geatpy as ea
import time
import pandas as pd
from matplotlib import pyplot as plt
from tqdm import tqdm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,CompoundKernel as C
import GPy
import warnings

plt.rcParams["font.sans-serif"]=["SimHei"] #设置字体
plt.rcParams["axes.unicode_minus"]=False #该语句解决图像中的“-”负号的乱码问题
warnings.filterwarnings('ignore')

select_suppliers = [
    'S140','S229','S361','S348','S151','S108','S395','S139','S340','S282','S308','S275','S329','S126','S131','S356','S268','S306','S307',
    'S352','S247','S284','S365','S031','S040','S364','S346','S294','S055','S338','S080','S218','S189','S086','S210','S074','S007','S273','S292'
]


gp_dict = {
    'A':[],
    'B':[],
    'C':[]
}


###########################################导入数据######################################
select_info = pd.read_excel('P2-1优化结果.xlsx')
file0 = pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name='企业的订货量（m³）')
file1 = pd.read_excel('附件1 近5年402家供应商的相关数据.xlsx',sheet_name='供应商的供货量（m³）')
loss_ratio_df = pd.read_excel('附件2 近5年8家转运商的相关数据.xlsx')


x_A_pred_list = pd.read_excel('P2-2A结果.xlsx').to_numpy()
x_B_pred_list = pd.read_excel('P2-2B结果.xlsx').to_numpy()
x_c_pred_list = pd.read_excel('P2-2C结果.xlsx').to_numpy()
########################################################################################


############################处理导入数据##################################################

order_volume =  file0[file0['供应商ID'].isin(select_suppliers)].iloc[:,2:]
supply_volume = file1[file1['供应商ID'].isin(select_suppliers)].iloc[:,2:]
error_df = (supply_volume - order_volume)/order_volume

y_mean_list,y_std_list = [],[]

### 在24周内，计算8家转运商的平均转运损耗率 ###
for i in range(loss_ratio_df.shape[0]):
    plt.figure(figsize=(10,5),dpi=400)
    lw = 2
    X = np.tile(np.arange(1,25),(1,10)).T
    X_plot = np.linspace(1,24,24)
    y = np.array(loss_ratio_df[loss_ratio_df['转运商ID'] == 'T' + str(i+1)].iloc[:,1:]).ravel()
    sub_df = pd.DataFrame(np.array(loss_ratio_df[loss_ratio_df['转运商ID']=='T'+str(i+1)].iloc[:,1:]).reshape(-1,24))
    y_mean = sub_df.mean(axis=0)
    y_std = sub_df.std(axis = 0)
    y_mean_list.append(y_mean)
    y_std_list.append(y_std)
    plt.scatter(X,y,c = 'grey',label = 'data')
    plt.plot(X_plot,y_mean,color = 'darkorange',lw = lw,alpha = 0.9,label = 'mean')
    plt.fill_between(X_plot,y_mean-1.*y_std,y_mean+1.*y_std,color = 'darkorange',alpha = 0.2)
    plt.xlabel('周期')
    plt.ylabel('转运损耗率')
    plt.title(f'转运商ID:T{str(i+1)}')
    plt.legend(loc = 'best',scatterpoints = 1,prop= {'size':8})
    plt.show()

alpha = np.array(y_mean_list).mean(axis=0)
select_A_ID = select_info[select_info['材料分类'] == 'A']['供应商ID']
select_B_ID = select_info[select_info['材料分类'] == 'B']['供应商ID']
select_C_ID = select_info[select_info['材料分类'] == 'C']['供应商ID']
select_suppliers = pd.unique(select_info['供应商ID'])

num_of_a = select_A_ID.shape[0]
num_of_b = select_B_ID.shape[0]
num_of_c = select_C_ID.shape[0]


############################ 训练高斯回归模型 ##########################################

def GP_reg(i):
    type_ = file0[file0['供应商ID'].isin(select_suppliers)].iloc[i,1]
    np.random.seed(1)
    y = error_df.iloc[i,:]
    X = order_volume.iloc[i,:]
    X = np.array(X[(y<1000)]).reshape(-1,1)
    y = np.array(y[(y<1000)]).ravel()
    k = GPy.kern.RBF(1)
    m = GPy.models.GPRegression(X,y.reshape(-1,1),k,normalizer=True)
    m.optimize()
    print(m)


    dy = np.sqrt(list(m['Gaussian_noise.variance'])[0]) * np.random.random(y.shape)


    # 训练高斯模型
    kernel = C(list(m['rbf.variance'])[0],(1e-3,1e3)) * RBF(list(m['rbf.lengthscale'])[0],(1e-5,1e5))

    gp = GaussianProcessRegressor(kernel = kernel,alpha = dy**1,n_restarts_optimizer=10)


    gp.fit(X,y)
    gp_dict[type_].append(gp)

    x = np.atleast_2d(np.linspace(0,max(X)[0],1000)).T
    y_pred,sigma = gp.predict(x,return_std=True)


    #画图
    #MSE
    plt.figure(dpi = 400)

    plt.plot(X,y,'r',markersize = 10,label= 'Observations')
    plt.plot(x,y_pred,'b-',label = 'Prediction')
    plt.fill(np.concatenate([x,x[::-1]]),
             np.concatenate([y_pred - 1.9600 * sigma,
                             (y_pred + 1.9600 * sigma)[::-1]]),
             alpha = .5,fc = 'b',ec = 'None',label = '95% confidence interval')

    plt.xlabel('订单量')
    plt.ylabel('误差率')
    plt.legend(loc = 'upper left')
    supplier = file0[file0['供应商ID'].isin(select_suppliers)].iloc[i,0]
    plt.title(f'原料{type_}供应商{supplier} |偏差率和订单量高斯过程拟合图')
    plt.show()


###############构建问题2-2模型####################
def get_range_list(type_,week_i = 1):
    df = file1[file1['材料分类'] == type_].iloc[:,2:]
    min_ = df.iloc[:,np.arange(week_i - 1,240,24)].min(axis = 1)
    max_ = df.iloc[:,np.arange(week_i - 1,240,24)].max(axis = 1)
    range_ = list(zip(min_,max_*1.5))
    range_ = [[i[0],i[1]+1] for i in range_]
    return range_

######### 2-2模型目标函数 ####################
Output_list = []
def aimfunc(Phen,V_a,V_b,V_c,CV,NIND):
    global V_a_list,V_b_list,V_c_list
    global V_tol_list,O_prepare_list
    global x_a_pred_list,x_b_pred_list,x_c_pred_list
    global df_A_all,df_B_all,df_C_all
    global Output_list
    global week_i

    C_trans = 1
    C_purchase = 100
    C_store = 1


    def error_pred(z,type_):
        a = np.array([gp_dict[type_][i].predict(z[:,[i]],return_std = True) for i in range(z.shape[1])])
        err_pred = a[:,0,:]
        err_std = a[:,1,:]
        np.random.seed(1)
        nor_err = np.random.normal(err_pred,err_std)
        err = np.transpose(nor_err) * 1e-2
        err *= z
        return err


    def convert(x,type_):
        if type_ == 'a':x_ = x * 1.2
        if type_ == 'b':x_ = x * 1.1
        if type_ == 'c':x_ = x * 1
        return x_


    z_a = Phen[:,0:num_of_a]
    z_b = Phen[:, num_of_a:num_of_a+num_of_b]
    z_c = Phen[:, num_of_a+num_of_b:]

    errorA = error_pred(z_a,'A')
    errorB = error_pred(z_b,'B')
    errorC = error_pred(z_c,'C')

    x_a0,x_b0,x_c0 = z_a + errorA,z_b+errorB,z_c+errorC
    x = np.hstack([x_a0,x_b0,x_c0])
    x_a = convert(x_a0,'a')
    x_b = convert(x_b0,'b')
    x_c = convert(x_c0,'c')

    #constraint 5

    e_a = 0.9
    e_b = 0.9
    e_c = 0.9

    # # constraint 2~4
    V_a2 = V_a * (1 - e_a) + x_a.sum(axis = 1)
    V_b2 = V_b * (1 - e_b) + x_b.sum(axis = 1)
    V_c2 = V_c * (1 - e_c) + x_c.sum(axis = 1)

    Output = (V_a * e_a * 0.6) + (V_b * e_b * 0.66) + (V_c * e_c * 0.72)
    Output_list.append(Output)

    f = C_trans * x.sum(axis=1) + C_purchase * (x_a.sum(axis = 1) + x_b.sum(axis = 1) + x_c.sum(axis = 1))
    f = f.reshape(-1,1)


    # constraint 1
    CV1 = (2.82  * 1e4 * 2 - x_a.sum(axis=1) * (1 - alpha[week_i - 1])/0.6 - x_b.sum(axis = 1) * (1 - alpha[week_i - 1]) / 0.66 -x_c.sum(axis = 1) * (1 - alpha[week_i - 1])/0.72)

    CV1 = CV1.reshape(-1,1)
    CV2 = (z_a.sum(axis = 1) + z_b.sum(axis = 1) + z_c.sum(axis = 1) - 4.8 * 1e4).reshape(-1,1)
    CV1 = np.hstack([CV1,CV2])

    return [f,CV1,V_a2,V_b2,V_c2,x_a0,x_b0,x_c0]

#####绘制图形 ######
def plot_pie(week_i,variable):
    global V_a_list,V_b_list,V_c_list
    global V_tol_list,O_prepare_list
    global x_a_pred_list,x_b_pred_list,x_c_pred_list
    global df_A_all,df_B_all,df_C_all
    global x_A_all,x_B_all,x_C_all

    select_A_ID = file1[file1['材料分类']=='A']['供应商ID']
    select_B_ID = file1[file1['材料分类']=='B']['供应商ID']
    select_C_ID = file1[file1['材料分类']=='C']['供应商ID']
    num_of_a = select_A_ID.shape[0]
    num_of_b = select_B_ID.shape[0]
    num_of_c = select_C_ID.shape[0]

    tol_v = [variable[0,:num_of_a].sum(),\
             variable[0,num_of_a:num_of_a+num_of_b].sum(),\
             variable[0,num_of_a+num_of_b:].sum()]
    print(f'原材料A在第{week_i}周订单量总额{tol_v[0]} \n\
    原材料B在第{week_i}周订单量总额{tol_v[1]} \n\
    原材料C在第{week_i}周订单量总额{tol_v[2]} \n\
    \n\
    原材料第{week_i}周订单量总额:{sum(tol_v)}')


    ###################plot A###################
    fig = plt.figure(dpi = 400)

    explode = (0.04,) * num_of_a
    labels = select_A_ID

    plt.pie(variable[0,:num_of_a],explode = explode,labels = labels,autopct='%1.1f%%')
    plt.title(f'原材料A在第{week_i}周订单比例')
    plt.savefig(f'./img/P2-2-Aweek{week_i}.png')
    # plt.show()
    fig = plt.figure(dpi = 400)

    explode = (0.04,) * num_of_b
    labels = select_B_ID

    plt.pie(variable[0,:num_of_b],explode = explode,labels = labels,autopct='%1.1f%%')
    plt.title(f'原材料B在第{week_i}周订单比例')
    plt.savefig(f'./img/P2-2-Bweek{week_i}.png')
    #plt.show

    fig = plt.figure(dpi = 400)

    explode = (0.04,) * num_of_c
    labels = select_C_ID

    plt.pie(variable[0,:num_of_c],explode = explode,labels = labels,autopct='%1.1f%%')
    plt.title(f'原材料C在第{week_i}周订单比例')
    plt.savefig(f'./img/P2-2-Cweek{week_i}.png')
    # plt.show()


    df_A = pd.DataFrame(dict(zip(select_A_ID,variable[0,:num_of_a])),index=[f'Week{week_i}'])
    df_B = pd.DataFrame(dict(zip(select_B_ID,variable[0,num_of_a:num_of_a+num_of_b])),index=[f'Week{week_i}'])
    df_C = pd.DataFrame(dict(zip(select_C_ID,variable[0,num_of_a+num_of_b:])),index=[f'Week{week_i}'])


def run_algorithm(week_i):
    global V_a_list,V_b_list,V_c_list
    global V_tol_list,O_prepare_list
    global x_a_pred_list,x_b_pred_list,x_c_pred_list
    global df_A_all,df_B_all,df_C_all
    global x_A_all,x_B_all,x_C_all
    global output_list

    """======================设置变量=============================="""
    tol_num = file1.shape[0]
    z_a = get_range_list('A',week_i)
    z_b = get_range_list('B',week_i)
    z_c = get_range_list('C',week_i)

    B = [[1,1]] * tol_num #第一个决策变量边界
    D = [1,] * tol_num
    ranges = np.vstack([z_a,z_b,z_c]).T#生成自变量的范围使得第一行的决策变量为上界，第二行的决策变量为下界
    borders = np.vstack(B).T
    varTypes = np.array(D)  #决策变量的类型，0表示连续，1表示离散
    """==================染色体编码设置========================"""
    Encoding = 'BG'#c采用二进制格雷编码
    codes = [0,] * tol_num #决策变量的编码方式，设置两个0表示两个决策变量均使用二进制编码
    precisions = [4,] * tol_num #决策变量的编码精度，表示二进制编码后能表示的决策变量的精度和可达到的小数点后六位
    scales = [0,]*tol_num#0表示采用算术刻度，1表示采用对数刻度
    FieldD = ea.crtfld(Encoding,varTypes,ranges,borders,precisions,codes,scales)#调用函数创建编码矩阵
    """===================遗传算法参数设置======================="""
    NIND = 100#遗传个体数目
    MAXGEN = 100 #最大遗传代数
    maxormins = [1]#列表元素1则表示对应的目标函数是最小化，元素为-1则表示对应的目标函数是最大化
    maxormins = np.array(maxormins)
    selectStyle = 'rws'#采用轮盘赌选择
    recStyle = 'xovdp'#采用两点交叉
    mutStyle = 'mutbin'#采用二进制染色体变异算子
    Lind = int(np.sum(FieldD[0,:]))#计算染色体长度
    pc = 0.8#交叉概率
    pm = 1/Lind#变异概率
    obj_trace = np.zeros((MAXGEN,2))#定义目标函数的数值记录器
    var_trace = np.zeros((MAXGEN,Lind))#染色体记录器，记录历代最优个体的染色体
    """=====================开始遗传算法进化======================"""
    strat_time = time.time()
    Chrom = ea.crtpc(Encoding,NIND,FieldD)#生成种群染色体矩阵
    variable = ea.bs2ri(Chrom,FieldD)#对初始种群进行编码
    CV = np.zeros((NIND,1))#初始化一个CV矩阵，（此时因为未搞定个体是否满足约束条件，因此初始化元素为，0暂认为所有个体均为可行解个体）
    V_a = V_a_list[-1]
    V_b = V_b_list[-1]
    V_c = V_c_list[-1]
    Objv,CV,V_a_new,V_b_new,V_c_new,x_a,x_b,x_c = aimfunc(variable,V_a,V_b,V_c,CV,NIND)#计算初始种群个体的目标函数值
    FitnV = ea.ranking(Objv,CV,maxormins)#根据目标函数大小分配适应度值
    best_ind = np.argmax(FitnV)#计算当代个体的最优序号
    #开始进化
    for gen in tqdm(range(MAXGEN),leave=False):
        SelCh = Chrom[ea.selecting(selectStyle,FitnV,NIND-1),:]#选择
        SelCh = ea.recombin(recStyle,SelCh,pc)#重组
        SelCh = ea.mutate(mutStyle,Encoding,SelCh,pm)#变异
        #把父代精英个体与子代的染色体进行合并，得到新一代种群
        Chrom = np.vstack([Chrom[best_ind,:],SelCh])
        Phen = ea.bs2ri(Chrom,FieldD) #对种群进行解码
        Objv,CV,V_a_new,V_b_new,V_c_new,x_a,x_b,x_c = aimfunc(Phen, V_a, V_b, V_c, CV, NIND)#求种群个体数目的函数值
        FitnV = ea.ranking(Objv,CV,maxormins)
        #记录
        best_ind = np.argmax(FitnV)#计算当前最优个体的序号
        obj_trace[gen,0] = np.sum(Objv)/Objv.shape[0]#记录当代种群的目标函数的均值
        obj_trace[gen,1] = Objv[best_ind]#记录当代种群最优个体目标函数值
        var_trace[gen,:] = Chrom[best_ind,:]#记录当代最优个体的染色体
    #进化完成
    end_time = time.time()
    ea.trcplot(obj_trace,[['种群个体目标函数值','种群最优个体目标函数值']])#绘制图像

    """==================输出结果======================"""
    best_gen = np.argmax(obj_trace[:,[1]])
    print('最优解的目标函数值：',obj_trace[best_gen,1])
    variable = ea.bs2ri(var_trace[[best_gen],:],FieldD)#解码得到最优表现型（即对应决策变量值）
    print("最优解的决策变量为：")
    for i in range(variable.shape[1]):
        print('z' + str(i)+'=',variable[0,i])
    V_tol = (V_a_new + V_b_new + V_c_new)[best_gen]
    V_tol_list.append(V_tol)
    O_prepare = (V_a_new/0.6+V_b_new/0.66+V_c_new/0.72)[best_gen]
    O_prepare_list.append(O_prepare)
    x_a_pred = x_a[best_gen]
    x_b_pred = x_b[best_gen]
    x_c_pred = x_c[best_gen]
    x_a_pred_list.append(x_a_pred)
    x_b_pred_list.append(x_b_pred)
    x_c_pred_list.append(x_c_pred)
    print('库存总量：',V_tol)
    print('预备产能：',O_prepare)

    print('该周产能：',Output_list[-1][best_gen])
    output_list.append(Output_list[-1][best_gen])
    print('用时:',end_time-strat_time,'秒')

    x_A = pd.DataFrame(dict(zip(select_A_ID,x_a_pred),index = [f'Week{week_i}']))
    x_B = pd.DataFrame(dict(zip(select_B_ID, x_b_pred), index=[f'Week{week_i}']))
    x_C = pd.DataFrame(dict(zip(select_C_ID, x_c_pred), index=[f'Week{week_i}']))

    x_A_all = pd.concat([x_A_all,x_A])
    x_B_all = pd.concat([x_B_all,x_B])
    x_C_all = pd.concat([x_C_all,x_C])


    #update_V_list
    V_a_list.append(V_a_new)
    V_b_list.append(V_b_new)
    V_c_list.append(V_c_new)

    return variable

############运用遗传算法求解##########

def pred_Nweeks(N=24):
    global V_a_list,V_b_list,V_c_list
    global V_tol_list,O_prepare_list
    global x_a_pred_list,x_b_pred_list,x_c_pred_list
    global df_A_all,df_B_all,df_C_all
    global x_A_all,x_B_all,x_C_all

    NIND = 1000#种群个体数
    V_a_init = np.tile(np.array(0.94*1e4),NIND)*2
    V_b_init = np.tile(np.array(0.94*1e4),NIND)*2
    V_c_init = np.tile(np.array(0.94*1e4),NIND)*2
    V_a_list,V_b_list,V_c_list = [V_a_init],[V_b_init],[V_c_init]

    df_A_all = pd.DataFrame([[]] * len(select_A_ID), index=select_A_ID).T
    df_B_all = pd.DataFrame([[]] * len(select_B_ID), index=select_B_ID).T
    df_C_all = pd.DataFrame([[]] * len(select_C_ID), index=select_C_ID).T

    x_A_all = pd.DataFrame([[]] * len(select_A_ID), index=select_A_ID).T
    x_B_all = pd.DataFrame([[]] * len(select_B_ID), index=select_B_ID).T
    x_C_all = pd.DataFrame([[]] * len(select_C_ID), index=select_C_ID).T

    V_tol_list,O_prepare_list = [],[]
    x_a_pred_list,x_b_pred_list,x_c_pred_list = [],[],[]

    for week_i in range(1,N+1):
        print(f'======================Week{week_i}=======================')
        variable = run_algorithm(week_i)
        plot_pie(week_i,variable)

    return [df_A_all,df_B_all,df_C_all,x_a_pred_list,x_b_pred_list,x_c_pred_list,V_tol_list,O_prepare_list]

df_A_all,df_B_all,df_C_all,x_a_pred_list,x_b_pred_list,x_c_pred_list,V_tol_list,O_prepare_list = pred_Nweeks(N=24)