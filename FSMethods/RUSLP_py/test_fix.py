"""
测试修复后的代码
"""

import numpy as np
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ruslp import ruslp
from construct_w import constructW
from litekmeans import litekmeans
from nmi_sqrt_lei import NMI_sqrt_lei
from acc_lei import ACC_Lei


def test_fix():
    """
    测试修复后的代码
    """
    print("测试修复后的RUSLP代码...")
    
    # 创建简单的测试数据
    np.random.seed(42)
    n_samples = 50
    n_features = 20
    n_classes = 3
    
    # 生成数据
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=n_samples, centers=n_classes, 
                     n_features=10, random_state=42)
    y = y.astype(int)  # 确保标签是整数
    
    # 添加噪声特征
    X_noise = np.random.randn(n_samples, n_features - 10) * 0.1
    X = np.hstack([X, X_noise])
    
    print(f"数据形状: {X.shape}")
    print(f"标签类型: {type(y[0])}")
    print(f"标签值: {np.unique(y)}")
    
    # 设置参数
    alpha = 1.0
    beta = 1.0
    gamma = 100.0
    lambda_val = 1.0
    T = 10  # 减少迭代次数用于快速测试
    S = 10
    
    # 初始化矩阵
    W = np.random.rand(n_features, n_classes)
    F = np.random.rand(n_classes, n_classes)
    G = np.random.rand(n_samples, n_classes)
    
    # 构建相似性图
    print("构建相似性图...")
    S_graph = constructW(X, {'NeighborMode': 'KNN', 'k': 3})
    L = np.diag(np.sum(S_graph.toarray(), axis=1)) - S_graph.toarray()
    
    # 运行RUSLP算法
    print("运行RUSLP算法...")
    feature_weights, feature_idx = ruslp(X, n_classes, W, F, G, L, 
                                        alpha, beta, gamma, lambda_val, T, S)
    
    print(f"算法完成！选择的特征: {feature_idx[:5]}")
    
    # 测试聚类评估
    print("测试聚类评估...")
    selected_features = feature_idx[:5]
    X_selected = X[:, selected_features]
    
    labels, _, _, _, _ = litekmeans(X_selected, n_classes, Replicates=1)
    print(f"聚类标签类型: {type(labels[0])}")
    print(f"聚类标签值: {np.unique(labels)}")
    
    # 测试评估指标
    nmi = NMI_sqrt_lei(y, labels)
    acc = ACC_Lei(y, labels)
    
    print(f"NMI: {nmi:.4f}")
    print(f"ACC: {acc:.4f}")
    
    print("测试完成！代码修复成功！")


if __name__ == "__main__":
    test_fix()
