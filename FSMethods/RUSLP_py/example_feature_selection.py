"""
RUSLP Feature Selection Example

This example demonstrates how to use the RUSLP algorithm for unsupervised feature selection.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, load_digits
from sklearn.preprocessing import StandardScaler
import os
import sys

# Add the current directory to Python path to import RUSLP modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ruslp import ruslp
from construct_w import constructW
from litekmeans import litekmeans
from nmi_max_lei import NMI_max_lei
from nmi_sqrt_lei import NMI_sqrt_lei
from acc_lei import ACC_Lei


def create_synthetic_data(n_samples=500, n_features=100, n_classes=5, noise=0.1):
    """
    Create synthetic dataset for testing
    
    Parameters:
    n_samples: number of samples
    n_features: number of features
    n_classes: number of classes
    noise: noise level
    
    Returns:
    X: feature matrix
    y: true labels
    """
    # Generate data with only first 20 features being informative
    X_informative, y = make_blobs(n_samples=n_samples, centers=n_classes, 
                                 n_features=20, random_state=42)
    
    # Add noise features
    X_noise = np.random.randn(n_samples, n_features - 20) * noise
    
    # Combine informative and noise features
    X = np.hstack([X_informative, X_noise])
    
    # Shuffle feature order
    feature_order = np.random.permutation(n_features)
    X = X[:, feature_order]
    
    return X, y, feature_order


def load_real_dataset(dataset_name='digits'):
    """
    Load real dataset for testing
    
    Parameters:
    dataset_name: name of the dataset ('digits' or 'wine')
    
    Returns:
    X: feature matrix
    y: true labels
    """
    if dataset_name == 'digits':
        from sklearn.datasets import load_digits
        data = load_digits()
        X, y = data.data, data.target
    elif dataset_name == 'wine':
        from sklearn.datasets import load_wine
        data = load_wine()
        X, y = data.data, data.target
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    return X, y


def run_ruslp_feature_selection(X, y, n_selected_features=50):
    """
    Run RUSLP feature selection algorithm
    
    Parameters:
    X: feature matrix (n_samples, n_features)
    y: true labels
    n_selected_features: number of features to select
    
    Returns:
    selected_features: indices of selected features
    feature_weights: weights of all features
    """
    n_samples, n_features = X.shape
    n_classes = len(np.unique(y))
    
    print(f"Dataset shape: {X.shape}")
    print(f"Number of classes: {n_classes}")
    
    # Initialize parameters
    alpha = 1.0      # Local preserving parameter
    beta = 1.0       # Sparsity parameter  
    gamma = 100.0    # Orthogonal constraint parameter
    lambda_val = 1.0 # Regularization parameter
    T = 50          # Outer iterations
    S = 50          # Inner iterations
    
    # Initialize matrices
    W = np.random.rand(n_features, n_classes)
    F = np.random.rand(n_classes, n_classes)
    G = np.random.rand(n_samples, n_classes)
    
    # Construct similarity graph
    print("Constructing similarity graph...")
    S_graph = constructW(X, {'NeighborMode': 'KNN', 'k': 5, 'WeightMode': 'HeatKernel'})
    L = np.diag(np.sum(S_graph.toarray(), axis=1)) - S_graph.toarray()
    
    # Run RUSLP algorithm
    print("Running RUSLP algorithm...")
    feature_weights, feature_idx = ruslp(X, n_classes, W, F, G, L, 
                                        alpha, beta, gamma, lambda_val, T, S)
    
    # Select top features
    selected_features = feature_idx[:n_selected_features]
    
    return selected_features, feature_weights, feature_idx


def evaluate_feature_selection(X, y, selected_features, n_runs=10):
    """
    Evaluate feature selection results using clustering
    
    Parameters:
    X: original feature matrix
    y: true labels
    selected_features: indices of selected features
    n_runs: number of clustering runs for evaluation
    
    Returns:
    results: dictionary with evaluation metrics
    """
    n_classes = len(np.unique(y))
    X_selected = X[:, selected_features]
    
    print(f"Evaluating with {len(selected_features)} selected features...")
    
    nmi_max_scores = []
    nmi_sqrt_scores = []
    acc_scores = []
    
    for i in range(n_runs):
        # Run clustering
        labels, _, _, _, _ = litekmeans(X_selected, n_classes, Replicates=1)
        
        # Calculate metrics
        nmi_max = NMI_max_lei(y, labels)
        nmi_sqrt = NMI_sqrt_lei(y, labels)
        acc = ACC_Lei(y, labels)
        
        nmi_max_scores.append(nmi_max)
        nmi_sqrt_scores.append(nmi_sqrt)
        acc_scores.append(acc)
    
    results = {
        'NMI_max': (np.mean(nmi_max_scores), np.std(nmi_max_scores)),
        'NMI_sqrt': (np.mean(nmi_sqrt_scores), np.std(nmi_sqrt_scores)),
        'ACC': (np.mean(acc_scores), np.std(acc_scores))
    }
    
    return results


def compare_with_all_features(X, y, n_runs=10):
    """
    Compare with clustering using all features
    
    Parameters:
    X: feature matrix
    y: true labels
    n_runs: number of clustering runs
    
    Returns:
    results: dictionary with evaluation metrics
    """
    n_classes = len(np.unique(y))
    
    print("Evaluating with all features...")
    
    nmi_max_scores = []
    nmi_sqrt_scores = []
    acc_scores = []
    
    for i in range(n_runs):
        # Run clustering
        labels, _, _, _, _ = litekmeans(X, n_classes, Replicates=1)
        
        # Calculate metrics
        nmi_max = NMI_max_lei(y, labels)
        nmi_sqrt = NMI_sqrt_lei(y, labels)
        acc = ACC_Lei(y, labels)
        
        nmi_max_scores.append(nmi_max)
        nmi_sqrt_scores.append(nmi_sqrt)
        acc_scores.append(acc)
    
    results = {
        'NMI_max': (np.mean(nmi_max_scores), np.std(nmi_max_scores)),
        'NMI_sqrt': (np.mean(nmi_sqrt_scores), np.std(nmi_sqrt_scores)),
        'ACC': (np.mean(acc_scores), np.std(acc_scores))
    }
    
    return results


def plot_feature_importance(feature_weights, feature_idx, n_top=20, title="Feature Importance"):
    """
    Plot feature importance
    
    Parameters:
    feature_weights: weights of all features
    feature_idx: indices sorted by importance
    n_top: number of top features to show
    title: plot title
    """
    plt.figure(figsize=(10, 6))
    
    # Get top features
    top_features = feature_idx[:n_top]
    top_weights = feature_weights[top_features]
    
    # Plot
    plt.bar(range(n_top), top_weights)
    plt.xlabel('Feature Rank')
    plt.ylabel('Feature Weight')
    plt.title(title)
    plt.xticks(range(n_top), [f'F{i+1}' for i in range(n_top)], rotation=45)
    plt.tight_layout()
    plt.show()


def main():
    """
    Main example function
    """
    print("=" * 60)
    print("RUSLP Feature Selection Example")
    print("=" * 60)
    
    # Example 1: Synthetic data
    print("\n1. Synthetic Dataset Example")
    print("-" * 30)
    
    X_syn, y_syn, true_informative = create_synthetic_data(n_samples=300, n_features=100, n_classes=5)
    print(f"Created synthetic dataset with {X_syn.shape[0]} samples and {X_syn.shape[1]} features")
    print(f"True informative features: {len(true_informative)}")
    
    # Run feature selection
    selected_features, feature_weights, feature_idx = run_ruslp_feature_selection(X_syn, y_syn, n_selected_features=20)
    
    # Evaluate results
    results_selected = evaluate_feature_selection(X_syn, y_syn, selected_features)
    results_all = compare_with_all_features(X_syn, y_syn)
    
    print("\nResults Comparison:")
    print("Metric\t\tSelected Features\tAll Features")
    print("-" * 50)
    for metric in ['NMI_max', 'NMI_sqrt', 'ACC']:
        selected_mean, selected_std = results_selected[metric]
        all_mean, all_std = results_all[metric]
        print(f"{metric}\t{selected_mean:.4f}±{selected_std:.4f}\t\t{all_mean:.4f}±{all_std:.4f}")
    
    # Plot feature importance
    plot_feature_importance(feature_weights, feature_idx, n_top=20, 
                          title="Feature Importance (Synthetic Data)")
    
    # Example 2: Real dataset
    print("\n\n2. Real Dataset Example (Digits)")
    print("-" * 40)
    
    try:
        X_real, y_real = load_real_dataset('digits')
        print(f"Loaded digits dataset with {X_real.shape[0]} samples and {X_real.shape[1]} features")
        
        # Run feature selection
        selected_features_real, feature_weights_real, feature_idx_real = run_ruslp_feature_selection(
            X_real, y_real, n_selected_features=30)
        
        # Evaluate results
        results_selected_real = evaluate_feature_selection(X_real, y_real, selected_features_real)
        results_all_real = compare_with_all_features(X_real, y_real)
        
        print("\nResults Comparison:")
        print("Metric\t\tSelected Features\tAll Features")
        print("-" * 50)
        for metric in ['NMI_max', 'NMI_sqrt', 'ACC']:
            selected_mean, selected_std = results_selected_real[metric]
            all_mean, all_std = results_all_real[metric]
            print(f"{metric}\t{selected_mean:.4f}±{selected_std:.4f}\t\t{all_mean:.4f}±{all_std:.4f}")
        
        # Plot feature importance
        plot_feature_importance(feature_weights_real, feature_idx_real, n_top=20, 
                              title="Feature Importance (Digits Dataset)")
        
    except Exception as e:
        print(f"Error with real dataset: {e}")
    
    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
