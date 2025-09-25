"""
RUSLP特征选择完整示例

这个示例展示了如何使用RUSLP算法进行无监督特征选择，
包括数据准备、算法运行、结果评估和可视化。
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ruslp import ruslp
from construct_w import constructW
from litekmeans import litekmeans
from nmi_sqrt_lei import NMI_sqrt_lei
from acc_lei import ACC_Lei
from load_datasets import load_synthetic_dataset, load_sklearn_dataset, print_dataset_info


def run_ruslp_feature_selection(X, y, n_selected_features=20, verbose=True):
    """
    运行RUSLP特征选择算法
    
    参数:
    X: 特征矩阵 (n_samples, n_features)
    y: 真实标签
    n_selected_features: 要选择的特征数量
    verbose: 是否显示详细信息
    
    返回:
    selected_features: 选择的特征索引
    feature_weights: 所有特征的权重
    feature_idx: 按重要性排序的特征索引
    """
    if verbose:
        print(f"开始RUSLP特征选择...")
        print(f"数据形状: {X.shape}")
        print(f"类别数量: {len(np.unique(y))}")
    
    n_samples, n_features = X.shape
    n_classes = len(np.unique(y))
    
    # 设置RUSLP参数
    alpha = 1.0      # 局部保持参数
    beta = 1.0       # 稀疏性参数
    gamma = 100.0    # 正交约束参数
    lambda_val = 1.0 # 正则化参数
    T = 50          # 外层迭代次数
    S = 50          # 内层迭代次数
    
    if verbose:
        print(f"参数设置: alpha={alpha}, beta={beta}, gamma={gamma}, lambda={lambda_val}")
    
    # 初始化矩阵
    np.random.seed(42)  # 设置随机种子以确保结果可重复
    W = np.random.rand(n_features, n_classes)
    F = np.random.rand(n_classes, n_classes)
    G = np.random.rand(n_samples, n_classes)
    
    # 构建相似性图
    if verbose:
        print("构建相似性图...")
    S_graph = constructW(X, {
        'NeighborMode': 'KNN', 
        'k': 5, 
        'WeightMode': 'HeatKernel'
    })
    L = np.diag(np.sum(S_graph.toarray(), axis=1)) - S_graph.toarray()
    
    # 运行RUSLP算法
    if verbose:
        print("运行RUSLP算法...")
    feature_weights, feature_idx = ruslp(X, n_classes, W, F, G, L, 
                                        alpha, beta, gamma, lambda_val, T, S)
    
    # 选择特征
    selected_features = feature_idx[:n_selected_features]
    
    if verbose:
        print(f"算法完成！选择了前{n_selected_features}个特征")
        print(f"选择的特征索引: {selected_features}")
    
    return selected_features, feature_weights, feature_idx


def evaluate_clustering_performance(X, y, selected_features, n_runs=10):
    """
    评估聚类性能
    
    参数:
    X: 原始特征矩阵
    y: 真实标签
    selected_features: 选择的特征索引
    n_runs: 评估运行次数
    
    返回:
    results: 包含评估指标的字典
    """
    n_classes = len(np.unique(y))
    X_selected = X[:, selected_features]
    
    nmi_scores = []
    acc_scores = []
    
    for i in range(n_runs):
        # 运行聚类
        labels, _, _, _, _ = litekmeans(X_selected, n_classes, Replicates=1)
        
        # 计算评估指标
        nmi = NMI_sqrt_lei(y, labels)
        acc = ACC_Lei(y, labels)
        
        nmi_scores.append(nmi)
        acc_scores.append(acc)
    
    results = {
        'NMI_mean': np.mean(nmi_scores),
        'NMI_std': np.std(nmi_scores),
        'ACC_mean': np.mean(acc_scores),
        'ACC_std': np.std(acc_scores),
        'NMI_scores': nmi_scores,
        'ACC_scores': acc_scores
    }
    
    return results


def plot_feature_importance(feature_weights, feature_idx, n_top=20, title="特征重要性"):
    """
    绘制特征重要性图
    
    参数:
    feature_weights: 特征权重
    feature_idx: 按重要性排序的特征索引
    n_top: 显示前n个特征
    title: 图表标题
    """
    plt.figure(figsize=(12, 6))
    
    # 获取前n个特征
    top_features = feature_idx[:n_top]
    top_weights = feature_weights[top_features]
    
    # 绘制柱状图
    plt.bar(range(n_top), top_weights, color='skyblue', edgecolor='navy', alpha=0.7)
    plt.xlabel('特征排名')
    plt.ylabel('特征权重')
    plt.title(title)
    plt.xticks(range(n_top), [f'F{i+1}' for i in range(n_top)], rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def compare_feature_numbers(X, y, feature_idx, max_features=30):
    """
    比较不同特征数量下的性能
    
    参数:
    X: 原始特征矩阵
    y: 真实标签
    feature_idx: 按重要性排序的特征索引
    max_features: 最大特征数量
    
    返回:
    results: 不同特征数量下的性能结果
    """
    n_features_list = [5, 10, 15, 20, 25, max_features]
    results = {}
    
    print("比较不同特征数量的性能:")
    print("特征数\tNMI\t\tACC")
    print("-" * 35)
    
    for n_features in n_features_list:
        if n_features > len(feature_idx):
            continue
            
        selected_features = feature_idx[:n_features]
        eval_results = evaluate_clustering_performance(X, y, selected_features, n_runs=5)
        
        results[n_features] = eval_results
        
        print(f"{n_features}\t{eval_results['NMI_mean']:.4f}±{eval_results['NMI_std']:.4f}\t"
              f"{eval_results['ACC_mean']:.4f}±{eval_results['ACC_std']:.4f}")
    
    return results


def main():
    """
    主函数 - 完整的特征选择示例
    """
    print("=" * 60)
    print("RUSLP无监督特征选择完整示例")
    print("=" * 60)
    
    # 示例1: 合成数据
    print("\n示例1: ")
    print("-" * 30)
    data = np.loadtxt("../../datasets/UNSW_iot/train_data.csv", delimiter=",")
    X = data[:, :-1]
    Y = data[:, -1]

    # 运行特征选择
    selected_features, feature_weights, feature_idx = run_ruslp_feature_selection(
        X, Y, n_selected_features=24
    )
    
    # 评估性能
    print("\n评估选择的特征:")
    eval_results = evaluate_clustering_performance(X, Y, selected_features)
    print(f"NMI: {eval_results['NMI_mean']:.4f} ± {eval_results['NMI_std']:.4f}")
    print(f"ACC: {eval_results['ACC_mean']:.4f} ± {eval_results['ACC_std']:.4f}")
    
    # 与所有特征对比
    print("\n与所有特征对比:")
    all_features_results = evaluate_clustering_performance(X, Y,
                                                          range(X.shape[1]))
    print(f"所有特征 NMI: {all_features_results['NMI_mean']:.4f} ± {all_features_results['NMI_std']:.4f}")
    print(f"所有特征 ACC: {all_features_results['ACC_mean']:.4f} ± {all_features_results['ACC_std']:.4f}")
    
    # 比较不同特征数量
    print("\n不同特征数量的性能比较:")
    compare_results = compare_feature_numbers(X, Y, feature_idx)
    
    # 绘制特征重要性
    plot_feature_importance(feature_weights, feature_idx, 
                          title="合成数据 - 特征重要性")
    
    # 示例2: 真实数据
    print("\n\n示例2: 真实数据集 (Digits)")
    print("-" * 40)
    
    try:
        # 加载Digits数据集
        X_real, y_real = load_sklearn_dataset('digits')
        y_real = y_real.astype(int)  # Ensure labels are integers
        print_dataset_info("Digits", X_real, y_real)
        
        # 运行特征选择
        selected_features_real, feature_weights_real, feature_idx_real = run_ruslp_feature_selection(
            X_real, y_real, n_selected_features=30
        )
        
        # 评估性能
        print("\n评估选择的特征:")
        eval_results_real = evaluate_clustering_performance(X_real, y_real, selected_features_real)
        print(f"NMI: {eval_results_real['NMI_mean']:.4f} ± {eval_results_real['NMI_std']:.4f}")
        print(f"ACC: {eval_results_real['ACC_mean']:.4f} ± {eval_results_real['ACC_std']:.4f}")
        
        # 与所有特征对比
        print("\n与所有特征对比:")
        all_features_results_real = evaluate_clustering_performance(X_real, y_real, 
                                                                  range(X_real.shape[1]))
        print(f"所有特征 NMI: {all_features_results_real['NMI_mean']:.4f} ± {all_features_results_real['NMI_std']:.4f}")
        print(f"所有特征 ACC: {all_features_results_real['ACC_mean']:.4f} ± {all_features_results_real['ACC_std']:.4f}")
        
        # 比较不同特征数量
        print("\n不同特征数量的性能比较:")
        compare_results_real = compare_feature_numbers(X_real, y_real, feature_idx_real, max_features=40)
        
        # 绘制特征重要性
        plot_feature_importance(feature_weights_real, feature_idx_real, 
                              title="Digits数据 - 特征重要性")
        
    except Exception as e:
        print(f"真实数据示例出错: {e}")
    
    print("\n" + "=" * 60)
    print("特征选择示例完成！")
    print("=" * 60)
    
    # 总结
    print("\n总结:")
    print("1. RUSLP算法成功选择了重要的特征")
    print("2. 选择的特征在聚类任务中表现良好")
    print("3. 算法能够识别数据的局部结构")
    print("4. 特征选择减少了数据维度，提高了效率")


if __name__ == "__main__":
    main()
