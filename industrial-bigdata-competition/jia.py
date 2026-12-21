import datetime
import itertools
import os
import shutil
from tqdm import tqdm

import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
import numpy as np
import pandas as pd

mpl.rcParams['font.sans-serif'] = ['SimHei']
mpl.rcParams['axes.unicode_minus'] = False

pd.set_option('display.float_format', lambda x: '%.7f' % x)

# ----------------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------------

field = np.array([
    '风场1',
    '风场2'
])
field_len = field.shape[0]

machine = np.array([
    [f'x{i}' for i in range(26, 50 + 1)],
    [f'x{i}' for i in range(25, 49 + 1)]
])
machine_len = machine[0].shape[0]

season = np.array(['春', '夏', '秋', '冬'])
season_len = season.shape[0]

period = np.array([f'{s}_{str(i).zfill(2)}' for s in season for i in range(1, 20 + 1)])
period_len = period.shape[0]

# ----------------------------------------------------------------------------------------------------

# 各风场对应的年份
years = {
    field[0]: [2018, 2019],
    field[1]: [2017, 2018]
}

# 完整的时间序列
time_series = {field[f]: pd.DataFrame(data={'time': pd.date_range(datetime.datetime(years[field[f]][0], 1, 1, 0, 0, 0),
                                                                  datetime.datetime(years[field[f]][1], 12, 31, 23, 59,
                                                                                    30), freq='30S')}, dtype=str) for f in range(field_len)}


# ----------------------------------------------------------------------------------------------------
# Data Manager
# ----------------------------------------------------------------------------------------------------

def read_csv(path):
    return pd.read_csv(path, encoding='utf-8') if os.path.exists(path) else None


class Data_Manager:
    def __init__(self):
        self.root = '训练集'

        if self._check_file:
            print('正在合并同一台风机的数据并修复缺失的时间段')
            self._merge_data

        self._prepare_dataset

        self.sample = pd.DataFrame(
            data=np.array([
                [*x0, x1, x2, x3, x4] for x0, x1, x2, x3, x4 in
                itertools.product(
                    np.vstack([list(itertools.product([field[f]], machine[f])) for f in range(field_len)]).tolist(),
                    # '风场', '风机'
                    period,  # '时段'
                    np.arange(1, 20 + 1) * 30,  # '时刻'
                    [None],  # '风速'
                    [None]  # '风向'
                )
            ]),
            columns=['风场', '风机', '时段', '时刻', '风速', '风向']
        )

        self.test_pred_df = self.sample.copy()

    @property
    def _prepare_dataset(self):

        """
                       [风场, 时段, 风机, 时刻, 特征]
        self.X_ : shape: (2, 17507, 25, 120, 2)    机舱数据，用作训练；特征 ['变频器电网侧有功功率', '外界温度']
        self.X0 : shape: (2, 17507, 25, 120, 2)    机舱数据，用作训练；特征 ['风速', '风向']
        self.Y0 : shape: (2, 17507, 25,  20, 2)    机舱数据，用作训练；特征 ['风速', '风向']
                             [风场, 时段, 风机, 特征]
        self.weather : shape: (2, 17520, 26, 2)    机舱数据+气象数据；特征 ['风速', '风向']

                       [风场, 时段]
        self.S  : shape: (2, 17507)                季节数据，用作训练

                       [风场, 时段, 时刻, 特征]
        self.W  : shape: (2, 17507, 14, 2)         气象数据，用作训练；特征 ['风速', '风向']


        """

        print(f'正在加载 {self.root}')

        '''
        部分数字说明
            730 * 24 - 13 : 730 天 <- 365 *  2; 24 小时; 13 个预留时间（小时），最前面预留11个小时，最后面预留2个小时
            17507 <- 730 * 24 - 13
            17520 <- 730 * 24
            120 : (1小时) 120个 (30秒)
            14 : 13个小时，14个时间点
        '''
        self.X_ = np.zeros((field_len, machine_len, 730 * 24 - 13, 120, 2),
                           dtype=np.float32)  # shape: (2, 25, 17507, 120, 2)
        self.X0 = np.zeros((field_len, machine_len, 730 * 24 - 13, 120, 2),
                           dtype=np.float32)  # shape: (2, 25, 17507, 120, 2)
        self.Y0 = np.zeros((field_len, machine_len, 730 * 24 - 13, 20, 2),
                           dtype=np.float32)  # shape: (2, 25, 17507, 20, 2)
        self.S = np.empty((field_len, 730 * 24 - 13), dtype=str)  # shape: (2, 17507)
        self.W = np.zeros((field_len, 730 * 24 - 13, 14, 2), dtype=np.float32)  # shape: (2, 17507, 14, 2)

        # columns = ['time', 'wind_spd', 'wind_dir']
        weather = {field[f]: read_csv(os.path.join(self.root, field[f], 'weather.csv')).fillna(0) for f in
                   range(field_len)}
        self.weather = {
            'time': {field[f]: weather[field[f]]['time'] for f in range(field_len)},
            'data': np.zeros((2, 26, 17520, 2), dtype=np.float32)
        }

        for f in range(field_len):

            self.weather['data'][f, 25, ...] = weather[field[f]][['wind_spd', 'wind_dir']].values

            for m in tqdm(range(machine_len)):
                datas = read_csv(os.path.join(self.root, field[f], machine[f][m]) + '.csv').fillna(0)

                # 11*120+1 : 正数第11个小时30秒开始
                # -2*120+1 : 倒数第2个小时结束（不包含最后2小时）
                # 每一个时段由每小时的第30秒开始第3600秒结束，共120个时刻
                self.X_[f, m, ...] = datas[11 * 120 + 1:-2 * 120 + 1][['变频器电网侧有功功率', '外界温度']].values.reshape(
                    730 * 24 - 13, 120, 2)
                self.X0[f, m, ...] = datas[11 * 120 + 1:-2 * 120 + 1][['风速', '风向']].values.reshape(730 * 24 - 13, 120,
                                                                                                   2)

                # 12*120+1 : 正数第12个小时30秒开始
                # -1*120+1 : 倒数第1个小时结束（不包含最后1小时）
                # 每一个时段由每小时的第30秒开始第600秒结束，共20个时刻
                self.Y0[f, m, ...] = datas[12 * 120 + 1:-1 * 120 + 1][['风速', '风向']].values.reshape(730 * 24 - 13, 120,
                                                                                                   2)[:, :20, :]

                self.weather['data'][f, m, ...] = datas[::120][['风速', '风向']].values

            self.S[f] = time_series[field[f]]['time'].str.split(' ').str.get(0).str.split('-').map(
                lambda x: season[np.ceil(int(x[1]) / 3).astype(int) - 1])[11 * 120:-2 * 120].values.reshape(
                730 * 24 - 13, 120)[:, 0]

            for i in range(730 * 24 - 13):
                self.W[f, i, ...] = weather[field[f]][i:i + 14][['wind_spd', 'wind_dir']].values

        self.X_ = np.moveaxis(self.X_, 1, 2)  # shape: (2, 17507, 25, 120, 2)
        self.X0 = np.moveaxis(self.X0, 1, 2)  # shape: (2, 17507, 25, 120, 2)

        self.Y0 = np.moveaxis(self.Y0, 1, 2)  # shape: (2, 17507, 25, 20, 2)

        self.weather['data'] = np.moveaxis(self.weather['data'], 1, 2)  # shape: (2, 17520, 26, 2)

    def load_test_data(self, test_findals=False):

        """
                            [风场, 时段, 风机, 时刻, 特征]
        self.test_X_ : shape: (2, 80, 25, 120, 2)       机舱数据，用作测试；特征 ['变频器电网侧有功功率', '外界温度']
        self.test_X0 : shape: (2, 80, 25, 120, 2)       机舱数据，用作测试；特征 ['风速', '风向']

                            [风场, 时段, 时刻, 特征]
        self.test_W  : shape: (2, 80, 14, 2)            气象数据，用作测试；特征 ['风速', '风向']
        """

        root = '测试集_决赛' if test_findals else '测试集_初赛'

        print(f'正在加载 {root}')

        self.test_X_ = np.zeros((field_len, machine_len, period_len, 120, 2),
                                dtype=np.float32)  # shape: (2, 25, 80, 120, 2)
        self.test_X0 = np.zeros((field_len, machine_len, period_len, 120, 2),
                                dtype=np.float32)  # shape: (2, 25, 80, 120, 2)
        self.test_W = np.zeros((field_len, period_len, 14, 2), dtype=np.float32)  # shape: (2, 80, 14, 2)

        # columns = ['时段', '时刻', '风速', '风向']
        weather = {field[f]: read_csv(os.path.join(root, field[f], 'weather.csv')).fillna(0) for f in range(field_len)}

        for f in range(field_len):
            for m in tqdm(range(machine_len)):
                for p in range(period_len):
                    datas = read_csv(os.path.join(root, field[f], machine[f][m], period[p]) + '.csv')
                    if datas is not None:
                        datas = datas.fillna(0)

                        self.test_X_[f, m, p, ...] = datas[['变频器电网侧有功功率', '外界温度']].values.reshape(120, 2)
                        self.test_X0[f, m, p, ...] = datas[['风速', '风向']].values.reshape(120, 2)
                    self.test_W[f, p, ...] = weather[field[f]].query(f"时段 == '{period[p]}'")[['风速', '风向']].values

        # shape: 风场，时段，风机，数据，特征
        self.test_X_ = np.moveaxis(self.test_X_, 1, 2)  # shape: (2, 80, 25, 120, 2)
        self.test_X0 = np.moveaxis(self.test_X0, 1, 2)  # shape: (2, 80, 25, 120, 2)

    def generate_indexes(self, val_times=1):

        self.train_indexes = {field[f]: {season[s]: None for s in range(season_len)} for f in range(field_len)}
        self.val_indexes = {field[f]: {i: np.array([]) for i in range(val_times)} for f in range(field_len)}

        for f in range(field_len):
            for s in range(season_len):
                season_indexes = np.where(season[s] == self.S[f])[0]

                train_indexes = np.random.choice(
                    season_indexes,
                    size=season_indexes.shape[0] - val_times * period_len // season_len,
                    replace=False
                )
                self.train_indexes[field[f]][season[s]] = train_indexes

                val_indexes = np.setdiff1d(season_indexes, train_indexes).reshape(val_times, period_len // season_len)
                for i in range(val_times):
                    self.val_indexes[field[f]][i] = np.hstack([self.val_indexes[field[f]][i], val_indexes[i]]).astype(
                        int)

    def get_indexes(self, f):
        indexes = np.array([])
        for s in range(season_len):
            indexes = np.hstack(
                [indexes, np.random.choice(self.train_indexes[field[f]][season[s]], size=20, replace=False)]).astype(
                int)
        return indexes

    @property
    def _merge_data(self):

        os.makedirs(self.root, exist_ok=True)
        [os.makedirs(os.path.join(self.root, field[f]), exist_ok=True) for f in range(field_len)]
        [shutil.copyfile(os.path.join('train', field[f], 'weather.csv'),
                         os.path.join(self.root, field[f], 'weather.csv')) for f in range(field_len)]

        for f in range(field_len):
            for m in range(machine_len):

                machine_dir = os.path.join('train', field[f], machine[f][m])

                machine_data_save_path = os.path.join(self.root, field[f], machine[f][m]) + '.csv'

                print(f'Merge {machine_dir} to {machine_data_save_path} ... \t', end='')

                # 用文件操作的方式将两年的数据合并, 用 pandas 合并太慢了
                with open(machine_data_save_path, 'a', encoding='utf-8') as f1:
                    f1.write('time,变频器电网侧有功功率,外界温度,风向,风速\n')  # 列名
                    for data_file in os.listdir(machine_dir):
                        with open(os.path.join(machine_dir, data_file), 'r', encoding='utf-8') as f2:
                            f1.writelines(f2.readlines()[1:])  # [1:] -> 首行是列名，不写入

                # 根据 'time' 这一列合并数据
                df = pd.merge(
                    left=time_series[field[f]],
                    right=read_csv(machine_data_save_path),
                    how='left',
                    on=['time']
                )

                df.loc[:, ['time', '变频器电网侧有功功率', '外界温度', '风速', '风向']].to_csv(machine_data_save_path,
                                                                             float_format='%.7f', index=False,
                                                                             encoding='utf-8')

                print('done!')

        # shutil.rmtree('train')

    @property
    def _check_file(self):
        for f in range(field_len):
            for m in range(machine_len):
                file = os.path.join(self.root, field[f], machine[f][m]) + '.csv'
                if not os.path.exists(file):
                    return True
                # print(f'{file} exists.')
            file = os.path.join(self.root, field[f], 'weather.csv')
            if not os.path.exists(file):
                return True
            # print(f'{file} exists.')
        return False

