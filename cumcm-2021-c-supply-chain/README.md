# 2021 全国大学生数学建模竞赛 C 题｜生产企业原材料的订购与运输

> 围绕 402 家供应商与 8 家转运商近 5 年的供货/转运历史数据，构建 **熵权法 + TOPSIS 评价筛选**、**高斯过程回归（GP）供货预测** 与 **`geatpy` 进化算法多约束优化** 的供应链订购与转运决策工程。

---

## 一、三问求解架构与数据流

```mermaid
flowchart LR
    RAW["近 5 年供货与转运数据<br/>(402 供应商 / 8 转运商)"] --> PRE["数据预处理与供货能力统计<br/>(数据预处理.py / 供应货物能力.py)"]
    PRE --> Q1["问题一：供应商综合评价<br/>MinMaxScaler + 熵权法 + TOPSIS<br/>(问题一代码.py)"]
    Q1 --> Q2A["问题二(1)：精简供货商筛选<br/>(问题二供货商筛选模型.py)"]
    Q2A --> Q2B["问题二(2)：未来供货预测与订货优化<br/>GaussianProcessRegressor / GPy<br/>+ geatpy 遗传进化求解"]
    Q2B --> Q2C["问题二(3)：转运商损耗分配<br/>(问题二转运模型.py)"]
    Q2C --> Q3["问题三：多目标综合订货优化<br/>(问题三订货方案模型.py)"]
```

---

## 二、全部 7 个脚本逐文件详表

| 脚本 | 行数 | 核心库 | 核心函数 / 算法 | 建模职责 |
| :--- | :---: | :--- | :--- | :--- |
| `数据预处理.py` | 141 | `numpy`, `pandas` | `count`, `out1`, `out2` | 清洗 402 家供应商订货/供货宽表，输出统计特征表。 |
| `供应货物能力.py` | 38 | `numpy`, `pandas`, `matplotlib` | 供货能力统计 | 量化并可视化不同供应商历史供货能力。 |
| `问题一代码.py` | 78 | `numpy`, `pandas`, `sklearn` | `cale`, `get_beta`, `entropyWeight`, `topsis` | **熵权法 + TOPSIS**：利用 `MinMaxScaler` 归一化，计算信息熵权重并输出供应商综合评分排序（筛选前 50 重要供应商）。 |
| `问题二供货商筛选模型.py` | 112 | `numpy`, `pandas`, `matplotlib` | `aimfunc` | 构建满足生产最低原材料需求的最小供应商集合优化目标函数。 |
| `问题二订货方案模型.py` | 417 | `sklearn`, `GPy`, `geatpy`, `tqdm` | `GP_reg`, `pred_Nweeks`, `get_range_list`, `aimfunc`, `run_algorithm`, `plot_pie` | 结合 **`GaussianProcessRegressor` / `GPy`** 预测未来多周供货量，并用 **`geatpy`** 进化算法求解 A/B/C 三类原材料的周度订货分配。 |
| `问题二转运模型.py` | 79 | `scipy`, `numpy`, `pandas` | 转运损耗最小化 | 结合 8 家转运商历史损耗率进行订货量-运力分配。 |
| `问题三订货方案模型.py` | 293 | `numpy`, `pandas`, `matplotlib` | `get_range_list`, `aimfunc`, `run_algorithm`, `plot_pie` | 在综合产能与损耗约束下进一步优化多周期订货方案并绘制结构饼图。 |

---

## 三、依赖与复现说明

- **核心依赖**：`numpy`, `pandas`, `scipy`, `scikit-learn`, `geatpy`, `GPy`, `tqdm`, `matplotlib`, `openpyxl`。
- **数据说明**：本仓库不含 `附件1 近5年402家供应商的相关数据.xlsx` 与 `附件2 近5年8家转运商的相关数据.xlsx`；请从国赛官网下载附件并放在本目录后运行。
