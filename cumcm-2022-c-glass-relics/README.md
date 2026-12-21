# 2022 全国大学生数学建模竞赛 C 题｜古代玻璃制品的成分分析与鉴别

> 完整实现古代玻璃文物风化规律探究、化学成分分类与亚类划分、未知类别文物鉴别及化学成分相关性差异检验的建模工程。
>
> **匿名论文附件**：[CUMCM2022_C_Glass_Relics_Paper.docx](paper/CUMCM2022_C_Glass_Relics_Paper.docx)（已移除作者/修改人元数据、姓名、学号与承诺书，1.60 MB）。

---

## 一、四问建模路线与流程图

```mermaid
flowchart LR
    DATA["原始表单数据<br/>(Q0数据预处理.py)"] --> Q1["问题一：表面风化规律<br/>Word2Vec + PCA + 一元线性回归<br/>风化前后均值反推"]
    DATA --> Q2["问题二：分类规律与亚类划分<br/>Fisher Score 特征选择<br/>+ KMeans 聚类与依据解释"]
    DATA --> Q3["问题三：未知文物鉴别<br/>RandomForest + GridSearchCV<br/>(对照 LR/SVC/DT/XGBoost)"]
    DATA --> Q4["问题四：成分关联与差异检验<br/>正态性检验 + Spearman<br/>T 检验 / Mann-Whitney U"]
```

### 核心结论摘要（源自随仓匿名论文）
- **问题一**：将颜色、纹饰与玻璃类型经 **Word2Vec** 词向量化并 **PCA** 降维，通过一元线性回归表明**铅钡玻璃抗风化能力强于高钾玻璃**；并基于风化/未风化样本统计规律反推风化前化学成分。
- **问题二**：借助 **Fisher Score**（`construct_W` + `fisher_score`）识别出区分两大类的主成分——**高钾玻璃**以 `SiO2`、`K2O` 相对含量高为特征，**铅钡玻璃**以 `PbO`、`BaO`、`SrO` 相对含量高为特征；再通过 `KMeans` 完成亚类划分。
- **问题三**：构建并网格搜索优化随机森林鉴别模型，论文记录测试集准确率由调优前的 **92%** 提升至 **100%**，同时完成敏感性分析与学习曲线诊断。
- **问题四**：依据差值正态性检验分别采用 **T 检验** 与 **Mann-Whitney U 检验**，揭示 `Al2O3–PbO`、`Al2O3–BaO`、`SiO2–Na2O`、`SiO2–CaO`、`SiO2–SrO`、`Fe2O3–BaO` 等在高钾与铅钡玻璃之间的显著关联差异。

---

## 二、全部 10 个脚本逐文件详表

| 脚本 | 行数 | 核心库 | 核心函数 / 算法 | 建模职责 |
| :--- | :---: | :--- | :--- | :--- |
| `Q0数据预处理.py` | 26 | `pandas` | 数据清洗 | 去除无效记录、缺失值处理与基础规整。 |
| `Q1词向量处理.py` | 128 | `gensim`, `sklearn` | `Word2Vec`, `PCA` | 将字符型类别（纹饰/颜色/类型）转为保留语义的稠密向量并降维。 |
| `Q1高钾玻璃化学成分含量分析.py` | 49 | `pandas`, `seaborn`, `matplotlib` | 描述性统计与可视化 | 高钾玻璃风化/未风化化学成分分布分析。 |
| `Q1铅钡玻璃化学含量成分分析.py` | 43 | `pandas`, `seaborn`, `matplotlib` | 描述性统计与可视化 | 铅钡玻璃风化/未风化化学成分分布分析。 |
| `Q1预测风化前后.py` | 77 | `numpy`, `pandas`, `matplotlib` | 均值差值统计反推 | 根据风化前后统计关系预测风化前化学成分含量。 |
| `Q2特征选择.py` | 357 | `scipy`, `sklearn` | `construct_W`, `fisher_score`, `feature_ranking` | 构建相似度权重矩阵并执行 Fisher Score 特征重要性排序。 |
| `Q2亚类划分的聚类效果.py` | 79 | `sklearn` | `KMeans` | 对高钾/铅钡样本执行亚类聚类并评估聚类效果。 |
| `Q2聚类后划分依据选择.py` | 112 | `sklearn`, `pandas` | 聚类结果特征归因 | 解释各亚类对应的关键化学成分划分依据。 |
| `Q3随机森林分类优化代码.py` | 284 | `sklearn`, `xgboost`, `scipy`, `seaborn` | `shujvqingxi`, `plot_learning_curve`, `GridSearchCV` | 随机森林主力建模与调参，横向对照 `LogisticRegression`/`SVC`/`DecisionTree`/`XGBoost`，含学习曲线绘制。 |
| `test.py` | 320 | `sklearn`, `xgboost`, `scipy`, `seaborn` | `shujvqingxi` | 扩展分类对比、PCA/标准化与敏感性验证草稿。 |

---

## 三、模型优缺点客观评价

- **优点**：`Word2Vec + PCA` 保留了纹饰/颜色/类型间的语义关联并降低维度；`Fisher Score + KMeans` 兼顾可解释性与聚类区分度；`RandomForest` 引入随机性缓解小样本过拟合；问题四针对不同分布选用参数/非参数检验，统计口径严谨。
- **局限**：风化前成分均值反推强依赖样本量；`Fisher Score` 为单变量评分，未显式刻画化学成分间的高阶特征组合与冗余。

---

## 四、复现说明

- **依赖**：`numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `gensim`, `matplotlib`, `seaborn`, `openpyxl`。
- **数据**：赛题原始 Excel 附件未随仓分发，请从全国大学生数学建模竞赛官网获取并放在脚本同级目录后运行。
