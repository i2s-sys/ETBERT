# RUSLP Python Implementation - Project Summary

## 项目概述

本项目将原始的MATLAB RUSLP (Robust Unsupervised Feature Selection with Local Preserving) 算法完整转换为Python实现。RUSLP是一种基于正交约束矩阵分解的无监督特征选择算法，能够在保持数据局部几何结构的同时选择最具判别性的特征。

## 转换完成的文件

### 核心算法文件
1. **ruslp.py** - 主要的RUSLP算法实现
2. **l21.py** - L2,1范数计算
3. **construct_w.py** - 相似性图构建
4. **eu_dist2.py** - 欧氏距离计算

### 工具函数
5. **litekmeans.py** - K-means聚类实现
6. **best_map.py** - 标签最佳匹配
7. **hungarian.py** - 匈牙利算法实现

### 评估函数
8. **mutual_info.py** - 互信息计算
9. **nmi_max_lei.py** - 标准化互信息(max版本)
10. **nmi_sqrt_lei.py** - 标准化互信息(sqrt版本)
11. **acc_lei.py** - 聚类准确率计算

### 测试和示例文件
12. **test_params_for_ruslp.py** - 参数测试
13. **test_origin_features.py** - 原始特征测试
14. **example_feature_selection.py** - 完整示例
15. **simple_example.py** - 简单使用示例
16. **load_datasets.py** - 数据集加载工具

### 配置文件
17. **__init__.py** - 包初始化
18. **requirements.txt** - 依赖包列表
19. **README.md** - 使用说明
20. **PROJECT_SUMMARY.md** - 项目总结

## 功能特点

### 1. 完整的算法实现
- 保持了原始MATLAB代码的所有功能
- 函数名称和参数完全一致
- 算法逻辑和数学公式完全对应

### 2. 优化的Python实现
- 使用NumPy和SciPy进行高效数值计算
- 使用scikit-learn进行聚类
- 支持稀疏矩阵操作

### 3. 易于使用的接口
- 清晰的函数文档和参数说明
- 完整的示例代码
- 简化的使用流程

### 4. 全面的测试支持
- 参数网格搜索
- 多种评估指标
- 与原始特征的对比

## 使用方法

### 快速开始

```python
# 1. 导入必要的模块
from ruslp import ruslp
from construct_w import constructW
from litekmeans import litekmeans
from nmi_sqrt_lei import NMI_sqrt_lei
from acc_lei import ACC_Lei

# 2. 准备数据
X = your_data  # (n_samples, n_features)
y = your_labels  # true labels for evaluation

# 3. 设置参数
n_classes = len(np.unique(y))
alpha = 1.0      # 局部保持参数
beta = 1.0       # 稀疏性参数
gamma = 100.0    # 正交约束参数
lambda_val = 1.0 # 正则化参数

# 4. 初始化矩阵
W = np.random.rand(X.shape[1], n_classes)
F = np.random.rand(n_classes, n_classes)
G = np.random.rand(X.shape[0], n_classes)

# 5. 构建相似性图
S_graph = constructW(X, {'NeighborMode': 'KNN', 'k': 5})
L = np.diag(np.sum(S_graph.toarray(), axis=1)) - S_graph.toarray()

# 6. 运行RUSLP算法
feature_weights, feature_idx = ruslp(X, n_classes, W, F, G, L, 
                                    alpha, beta, gamma, lambda_val, 50, 50)

# 7. 选择特征并评估
selected_features = feature_idx[:20]  # 选择前20个特征
X_selected = X[:, selected_features]
labels, _, _, _, _ = litekmeans(X_selected, n_classes)
nmi = NMI_sqrt_lei(y, labels)
acc = ACC_Lei(y, labels)
```

### 运行示例

```bash
# 运行简单示例
python simple_example.py

# 运行完整示例
python example_feature_selection.py

# 测试参数
python test_params_for_ruslp.py
```

## 算法原理

RUSLP算法通过以下优化问题实现特征选择：

```
min_W,b,B,E ||XW + b1' - GF'||^2,1 + λ1 * Tr(W'X'LXW) + λ2 * ||W||_21
s.t. B'B = I, E'E = I, E≥0
```

其中：
- `||XW + b1' - GF'||^2,1` 是重构误差的L2,1范数
- `Tr(W'X'LXW)` 是局部保持项
- `||W||_21` 是特征选择的稀疏性约束
- `B'B = I, E'E = I` 是正交约束

## 参数说明

### 主要参数
- **alpha (λ1)**: 局部保持参数，控制局部结构保持程度
- **beta (λ2)**: 稀疏性参数，控制特征选择的稀疏程度
- **gamma (λ3)**: 正交约束参数，通常设为100
- **lambda_val (λ4)**: 正则化参数，平衡各项

### 参数调优建议
- alpha: [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
- beta: [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
- gamma: [100] (通常固定)
- lambda_val: [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]

## 评估指标

### 聚类质量指标
- **NMI (Normalized Mutual Information)**: 标准化互信息
- **ACC (Accuracy)**: 聚类准确率

### 特征选择质量
- **Feature Weights**: 特征权重，反映特征重要性
- **Feature Ranking**: 特征排序，按重要性排列

## 依赖包

```
numpy>=1.19.0
scipy>=1.7.0
scikit-learn>=1.0.0
matplotlib>=3.3.0
```

## 注意事项

1. **数据预处理**: 建议对数据进行标准化处理
2. **参数调优**: 不同数据集需要不同的参数设置
3. **计算复杂度**: 算法复杂度较高，大数据集需要较长计算时间
4. **局部结构**: 算法假设数据具有局部几何结构

## 扩展功能

### 支持的数据集格式
- NumPy数组
- .mat文件 (需要scipy)
- sklearn内置数据集

### 可扩展的评估指标
- 可以添加更多聚类评估指标
- 支持自定义相似性度量
- 支持不同的图构建方法

## 性能优化

### 已实现的优化
- 使用NumPy向量化操作
- 稀疏矩阵支持
- 高效的K-means实现

### 可进一步优化的方面
- 并行计算支持
- GPU加速
- 内存优化

## 总结

本Python实现完整地转换了原始MATLAB RUSLP算法，保持了所有核心功能和算法特性。通过提供清晰的接口、完整的文档和丰富的示例，使得RUSLP算法更容易在Python环境中使用和研究。该实现为无监督特征选择研究提供了一个可靠的工具。
