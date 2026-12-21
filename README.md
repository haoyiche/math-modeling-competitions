# Mathematical Modeling & Industrial Big Data Competitions

> 个人数学建模竞赛与工业大数据竞赛 Python 求解代码合集。仅精选**多脚本、结构完整、具有实际求解流程**的 5 场赛题工程，剔除了原始大表、论文 PDF/Word（含队伍个人信息）及零散草稿。

---

## 一、赛题总览

| 子目录 | 竞赛 / 赛题 | 核心方法与技术栈 | Python 脚本数 |
| :--- | :--- | :--- | :---: |
| **[`cumcm-2022-c-glass-relics/`](cumcm-2022-c-glass-relics/)** | 2022 全国大学生数学建模竞赛 C 题（古代玻璃制品成分分析与鉴别） | 词向量预处理、高钾/铅钡成分分析、风化预测、亚类聚类、特征选择与随机森林优化 | 10 |
| **[`cumcm-2021-c-supply-chain/`](cumcm-2021-c-supply-chain/)** | 2021 全国大学生数学建模竞赛 C 题（生产企业原材料订购与运输） | 数据预处理、供货能力量化、供应商综合评价筛选、订货与转运优化模型 | 7 |
| **[`huazhong-cup-b/`](huazhong-cup-b/)** | 华中杯数学建模挑战赛 B 题 | 相关性分析、数据扩充、LSTM 时序预测、动量策略与 Q1–Q4 优化求解 | 11 |
| **[`mathorcup-d/`](mathorcup-d/)** | MathorCup 高校数学建模挑战赛 D 题 | 问题一至问题三建模与求解脚本 | 4 |
| **[`industrial-bigdata-competition/`](industrial-bigdata-competition/)** | 全国工业大数据创新竞赛 | 神经网络（ANN）及多模型特征建模与对比实验 | 5 |

---

## 二、目录结构

```text
math-modeling-competitions/
├── README.md
├── LICENSE                               # MIT 协议
├── .gitignore
├── cumcm-2022-c-glass-relics/            # 国赛 C 题（10 个 .py）
├── cumcm-2021-c-supply-chain/            # 2021 国赛 C 题（7 个 .py）
├── huazhong-cup-b/                       # 华中杯 B 题（11 个 .py）
├── mathorcup-d/                          # MathorCup D 题（4 个 .py）
└── industrial-bigdata-competition/       # 全国工业大数据竞赛（5 个 .py）
```

---

## 三、运行说明与免责声明

- **依赖栈**：`numpy`、`pandas`、`scipy`、`scikit-learn`、`matplotlib`、`torch` / `tensorflow`（视具体赛题脚本而定）。
- **语法校验**：全部 **37 个 `.py` 脚本**均已通过 Python `ast.parse` 语法检查（`0 errors`）。
- **数据与论文**：本仓库**不含**赛题原始 `.xlsx`/`.csv` 数据集及参赛论文文档；复现前请从对应竞赛官网获取赛题附件并按脚本内输入路径放置。

---

## 四、开源协议

本仓库源码基于 [MIT License](LICENSE) 发布。
