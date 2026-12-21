# Mathematical Modeling & Industrial Big Data Competitions

> 个人数学建模竞赛与工业大数据竞赛 Python 求解代码合集。仅精选 **5 场多脚本、结构完整、具有实际建模求解闭环** 的赛题工程（共 **37 个 `.py` 脚本**），包含详尽的代码解析、匿名参赛论文及脱敏论文精华；已严格剔除包含个人姓名、学号、联系方式与承诺书的原始文档及大型赛题附件。

---

## 一、建模方法图谱

```mermaid
mindmap
  root((Math Modeling<br/>& Competitions))
    优化与运筹规划
      CUMCM 2021 C
        熵权法 + TOPSIS
        GP 预测 + geatpy 进化优化
      MathorCup D
        Numba JIT 选址成本评估
        K-Means++ 分块 + DBSCAN
    统计分析与集成学习
      CUMCM 2022 C
        Word2Vec + PCA 语义回归
        Fisher Score + KMeans
        RF + GridSearchCV + 参数/非参数检验
    深度学习与时序预测
      Huazhong Cup B
        Spearman + PCA 因子筛选
        双层 LSTM 级联预测
      Industrial Big Data
        手写 NumPy/SciPy BP 网络
        TensorFlow LSTM 多维时序
    量化交易决策
      Huazhong Cup B (Q4)
        凯特勒通道 (Ketler)
        动量策略 (momentum)
```

---

## 二、赛题总览与论文/文档导航

| 子目录 | 竞赛与赛题 | 核心数学模型与关键库 | 代码规模 | 论文 / 文档 |
| :--- | :--- | :--- | :---: | :--- |
| **[`cumcm-2022-c-glass-relics/`](cumcm-2022-c-glass-relics/)** | 2022 国赛 C 题：古代玻璃制品成分分析与鉴别 | `Word2Vec` + `PCA`、回归、`Fisher Score`、`KMeans`、`RandomForest` + `GridSearchCV`、`XGBoost`、T/Mann-Whitney U 检验 | 10 `.py` | [详尽 README](cumcm-2022-c-glass-relics/README.md) · [匿名论文 (.docx)](cumcm-2022-c-glass-relics/paper/CUMCM2022_C_Glass_Relics_Paper.docx) |
| **[`cumcm-2021-c-supply-chain/`](cumcm-2021-c-supply-chain/)** | 2021 国赛 C 题：原材料订购与运输 | 熵权法 + `TOPSIS`、`GaussianProcessRegressor` / `GPy`、`geatpy` 进化算法、转运损耗分配 | 7 `.py` | [详尽 README](cumcm-2021-c-supply-chain/README.md) |
| **[`huazhong-cup-b/`](huazhong-cup-b/)** | 华中杯 B 题：数字经济指数预测与量化决策 | `Spearman` / `PCA`、双层 `LSTM`（成交量 → 收盘价级联）、凯特勒通道与动量策略 | 11 `.py` | [详尽 README](huazhong-cup-b/README.md) · [脱敏论文摘要](huazhong-cup-b/docs/paper_summary.md) |
| **[`mathorcup-d/`](mathorcup-d/)** | 2022 MathorCup D 题：弱覆盖区域站址规划 | `numba @jit` 加速选址评估、`KMeans++` 分块 + `DBSCAN(eps=20)` / `OPTICS`、轮廓系数/CH/DBI | 4 `.py` | [详尽 README](mathorcup-d/README.md) |
| **[`industrial-bigdata-competition/`](industrial-bigdata-competition/)** | 全国工业大数据创新竞赛：多维时序建模 | `Data_Manager` 多维数据管理、手写 `ann.py`（反向传播 + `scipy.optimize.minimize`）、`LSTM` | 5 `.py` | [详尽 README](industrial-bigdata-competition/README.md) |

---

## 三、目录结构

```text
math-modeling-competitions/
├── README.md                               # 总览与方法图谱
├── LICENSE                                 # MIT 协议
├── .gitignore                              # 忽略赛题大表与敏感文档（仅放行 paper/*.docx）
├── cumcm-2022-c-glass-relics/              # 2022 国赛 C 题（10 .py + 匿名论文 .docx）
│   ├── README.md
│   ├── paper/CUMCM2022_C_Glass_Relics_Paper.docx
│   └── *.py
├── cumcm-2021-c-supply-chain/              # 2021 国赛 C 题（7 .py）
│   ├── README.md
│   └── *.py
├── huazhong-cup-b/                         # 华中杯 B 题（11 .py + 脱敏摘要）
│   ├── README.md
│   ├── docs/paper_summary.md
│   └── *.py
├── mathorcup-d/                            # MathorCup D 题（4 .py）
│   ├── README.md
│   └── *.py
└── industrial-bigdata-competition/         # 全国工业大数据竞赛（5 .py）
    ├── README.md
    └── *.py
```

---

## 四、合规、验证与复现说明

- **语法校验**：全部 **37 个 `.py` 文件**均已通过 Python `ast.parse` 语法检查（`0 errors`）。
- **隐私脱敏**：
  - `cumcm-2022-c-glass-relics/paper/CUMCM2022_C_Glass_Relics_Paper.docx` 已剥离 `docProps` 作者元数据并通过全量 XML 检索确认无姓名/学号/手机号/承诺书；
  - 含承诺书或联系方式的华中杯原稿仅提取脱敏摘要 [paper_summary.md](huazhong-cup-b/docs/paper_summary.md)；未经全文文本核验的 MathorCup PDF 原稿未上传。
- **复现数据**：赛题原始 `.xlsx` / `.csv` 数据集需从对应竞赛官网获取并放到子目录同级位置后运行。

---

## 五、开源协议

本仓库源码基于 [MIT License](LICENSE) 发布。
