# 全国工业大数据创新竞赛｜多维风场/工业设备时序建模

> 面向多风场 / 多机组 / 多季节与周期的工业多维时序预测数据，实现 **统一多维数据管理器（`Data_Manager`）**，并并行探索 **纯 NumPy/SciPy 手写反向传播神经网络** 与 **TensorFlow LSTM 深度时序预测** 两条建模路线。

---

## 一、双路线建模架构

```mermaid
flowchart LR
    RAW["多维工业气象/设备时序数据<br/>(field × machine × season × period × years)"] --> DM["jia.py: Data_Manager<br/>统一加载、切片与可视化"]
    DM --> ANN["路线 A：手写全连接神经网络<br/>(ann.py + ma.py)<br/>forward_propagate / cost / backprop<br/>+ scipy.optimize.minimize"]
    DM --> LSTM["路线 B：深度时序预测<br/>(jkl.py / jsw.py)<br/>MinMaxScaler + create_dataset<br/>+ TensorFlow LSTM"]
```

---

## 二、全部 5 个脚本逐文件详表

| 脚本 | 行数 | 核心库 | 核心类 / 函数 | 建模职责 |
| :--- | :---: | :--- | :--- | :--- |
| `jia.py` | 294 | `numpy`, `pandas`, `matplotlib`, `tqdm` | `Data_Manager`, `read_csv` | 多维工业时序数据读取、管理、切片组织与 3D/多维分布可视化。 |
| `ann.py` | 158 | `numpy`, `scipy`, `pandas`, `sklearn` | `sigmod`, `sigmod_gradient`, `forward_propagate`, `cost`, `backprop` | **从零手写反向传播神经网络**：不依赖深度学习框架，基于矩阵运算与 `scipy.optimize.minimize` 实现参数寻优。 |
| `ma.py` | 293 | `numpy`, `matplotlib` | 联调入口 | 调用 `jia.Data_Manager` 与 `ann` 模块完成数据维度检查与训练/评估流程。 |
| `jkl.py` | 255 | `tensorflow`, `sklearn`, `numpy`, `pandas` | `create_dataset`, `MinMaxScaler`, `LSTM` | 读取气象/工业特征序列（`dm.weather['data']`），构造 13 步滑动窗口并训练 LSTM 预测模型。 |
| `jsw.py` | 239 | `tensorflow`, `sklearn`, `numpy`, `pandas` | `create_dataset`, `MinMaxScaler`, `LSTM` | 同系列的 LSTM 参数与特征构造对照版本。 |

---

## 三、依赖与说明

- **核心依赖**：`numpy`, `pandas`, `scipy`, `scikit-learn`, `tensorflow`, `matplotlib`, `tqdm`。
- **数据说明**：原始竞赛数据集未随公开仓库分发；运行前需准备对应目录结构供 `Data_Manager` 加载。
