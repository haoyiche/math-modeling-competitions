# 2022 MathorCup 高校数学建模挑战赛 D 题｜移动通信网络弱覆盖站址规划

> 面向大规模移动通信栅格弱覆盖数据，开展 **微/宏基站选址成本-业务量优化（Numba JIT 加速）** 与 **`K-Means++` 分块 + `DBSCAN` 传递性簇划分** 两阶段聚类求解。

---

## 一、核心建模思想与流程图

```mermaid
flowchart LR
    RAW["弱覆盖栅格与现网站址<br/>(剔除业务量 ≤ 1 的噪声点,<br/>占比 < 0.01%)"] --> Q12["问题一 / 二：基站选址与成本优化<br/>@jit(nopython=True) 加速评估<br/>(问题一代码.py / 问题二代码.py)"]
    RAW --> KM["阶段一：KMeans(k-means++)<br/>大区域空间分块<br/>降低密度不均影响"]
    KM --> DB["阶段二：DBSCAN / OPTICS<br/>(邻域半径 ε = 20, 传递性簇合并)<br/>+ 轮廓系数/CH/DBI 评估"]
```

---

## 二、全部 4 个脚本逐文件详表

| 脚本 | 行数 | 核心库 | 核心函数 / 算法 | 建模职责 |
| :--- | :---: | :--- | :--- | :--- |
| `question.py` | 21 | `numpy`, `pandas`, `matplotlib` | 公共辅助 | 基础数据加载与绘图辅助入口。 |
| `问题一代码.py` | 147 | `numba`, `numpy`, `pandas` | `@jit(nopython=True) func(df, fu1, ththa)` | 基于密集区坐标边界判定，累计宏基站 / 微基站建设总成本 `W` 与覆盖业务量 `B`，利用 Numba 加速大规模栅格遍历。 |
| `问题二代码.py` | 47 | `numpy`, `pandas`, `matplotlib` | `func` | 问题二扩展评估与参数计算脚本。 |
| `问题三代码.py` | 359 | `sklearn` | `KMeans(init="k-means++")`, `DBSCAN`, `OPTICS`, `silhouette_score`, `calinski_harabasz_score`, `davies_bouldin_score` | 先过滤低业务量弱覆盖栅格（`traffic <= 1`），再执行 `K-Means++` 分块与 `DBSCAN(eps=20)` 分簇，并输出多维聚类内部评价指标。 |

---

## 三、依赖与说明

- **核心依赖**：`numpy`, `pandas`, `scikit-learn`, `numba`, `matplotlib`, `openpyxl`。
- **隐私与数据说明**：已排除包含队员/队伍信息的 `DMC2205773.pdf`、承诺书及原始赛题栅格 CSV；如需运行请从 MathorCup 官网获取附件数据。
