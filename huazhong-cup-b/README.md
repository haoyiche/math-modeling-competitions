# 华中杯数学建模挑战赛 B 题｜数字经济板块指数预测与量化交易决策

> 面向高维金融市场指标的特征筛选、**双层 LSTM 时序预测**（成交量 → 收盘价两阶段级联）及考虑交易佣金的**量化交易回测策略**工程。
>
> **脱敏论文精华**：[docs/paper_summary.md](docs/paper_summary.md)（已移除原始参赛文档中的承诺书、学校信息与联系电话，保留摘要、问题脉络与第三问 LSTM 拓扑记录）。

---

## 一、四问建模与交易回测流水线

```mermaid
flowchart LR
    RAW["高维金融指标表"] --> Q1["问题一：主要指标提取<br/>逐列 Spearman / PCA + Spearman<br/>(Q1.py / 相关性分析.py)"]
    Q1 --> Q2["问题二：成交量预测<br/>48 步滑动窗口 + LSTM<br/>(Q2.py / 数据扩充.py / lstm.py)"]
    Q2 --> Q3["问题三：收盘价预测<br/>融合预测成交量的双层 LSTM<br/>LSTM(48,96)→Dropout→LSTM(64)"]
    Q3 --> Q4["问题四：含佣金交易决策<br/>预测买卖点 / 凯特勒通道 (Ketler)<br/>动量策略 (momentum) / RF 对照"]
```

- **历史论文回测指标（方案一，源自脱敏摘要）**：总收益率 **`2.4%`**、信息比率 **`66.53%`**、最大回撤率 **`1.42%`**（注：历史赛题区间回测值，不构成投资建议）。

---

## 二、全部 11 个脚本逐文件详表

| 脚本 | 行数 | 核心库 | 核心类 / 函数 | 建模职责 |
| :--- | :---: | :--- | :--- | :--- |
| `Q1.py` | 42 | `sklearn`, `pandas` | `PCA`, `MinMaxScaler` | 将数字经济板块多指标归一化并做 PCA 融合降维。 |
| `相关性分析.py` | 95 | `pandas`, `seaborn`, `sklearn` | `MinMaxScaler`, Spearman 相关 | 逐列指标与融合指标相关性热力图与关键因子筛选。 |
| `数据扩充.py` | 89 | `numpy`, `pandas` | 样本扩充 | 构造扩充时序训练集以缓解小样本过拟合。 |
| `lstm.py` / `ltsm.py` | 80 / 75 | `tensorflow`, `sklearn` | `LSTM`, `StandardScaler` | 早期单变量/多变量 LSTM 预测原型与对照版本。 |
| `Q2.py` | 149 | `tensorflow`, `sklearn`, `matplotlib` | `time_series_to_supervised`, `LSTM` | 基于前 48 步成交量与主要相关指标训练成交量预测模型。 |
| `Q3.py` | 151 | `tensorflow`, `sklearn`, `matplotlib` | `time_series_to_supervised`, 双层 `LSTM` | 融合前 48 步收盘价、核心指标与 Q2 预测成交量预测未来收盘价。 |
| `Q4_1.py` | 104 | `numpy`, `pandas` | 交易回测计算 | 基于预测收盘价生成买卖信号，计算收益、回撤与信息比率。 |
| `Q4_2.py` | 266 | `pandas` | `Ketler`, `Strategy` | 实现**凯特勒通道（Keltner-style）**交易策略类与回测引擎。 |
| `动量策略.py` | 159 | `numpy`, `pandas`, `matplotlib` | `momentum`, `momentum_plot`, `candel_momen_plot` | 动量指标策略回测与 K 线/收益可视化。 |
| `求解.py` | 226 | `sklearn`, `matplotlib` | `RandomForest`, `MinMaxScaler`, `GridSearchCV` | 随机森林对照建模与策略求解验证。 |

---

## 三、依赖与说明

- **主要依赖**：`tensorflow`（Keras LSTM）、`numpy`、`pandas`、`scikit-learn`、`matplotlib`、`seaborn`。
- **数据说明**：原始赛题行情表格未随仓库分发；本目录代码仅用于数学建模方法归档与复现研究。
