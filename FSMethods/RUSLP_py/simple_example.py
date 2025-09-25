"""
Simple RUSLP Feature Selection Example

This is a minimal example showing how to use RUSLP for feature selection.
"""

import numpy as np
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ruslp import ruslp
from construct_w import constructW
from litekmeans import litekmeans
from nmi_sqrt_lei import NMI_sqrt_lei
from acc_lei import ACC_Lei


def simple_feature_selection_example():
    """
    Simple example of RUSLP feature selection
    """
    print("RUSLP Feature Selection - Simple Example")
    print("=" * 50)
    
    # 1. Create or load data
    print("1. Creating synthetic dataset...")
    np.random.seed(42)
    
    # Create synthetic data with informative and noise features
    n_samples = 200
    n_features = 50
    n_classes = 4
    
    # Generate informative features (first 15 features)
    from sklearn.datasets import make_blobs
    X_informative, y = make_blobs(n_samples=n_samples, centers=n_classes, 
                                 n_features=15, random_state=42)
    y = y.astype(int)  # Ensure labels are integers
    
    # Add noise features
    X_noise = np.random.randn(n_samples, n_features - 15) * 0.1
    
    # Combine and shuffle features
    X = np.hstack([X_informative, X_noise])
    feature_order = np.random.permutation(n_features)
    X = X[:, feature_order]
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Number of classes: {n_classes}")
    
    # 2. Setup RUSLP parameters
    print("\n2. Setting up RUSLP parameters...")
    
    alpha = 1.0      # Local preserving parameter
    beta = 1.0       # Sparsity parameter  
    gamma = 100.0    # Orthogonal constraint parameter
    lambda_val = 1.0 # Regularization parameter
    T = 30          # Outer iterations (reduced for speed)
    S = 30          # Inner iterations (reduced for speed)
    
    # Initialize matrices
    W = np.random.rand(n_features, n_classes)
    F = np.random.rand(n_classes, n_classes)
    G = np.random.rand(n_samples, n_classes)
    
    print(f"   Parameters: alpha={alpha}, beta={beta}, gamma={gamma}, lambda={lambda_val}")
    
    # 3. Construct similarity graph
    print("\n3. Constructing similarity graph...")
    S_graph = constructW(X, {
        'NeighborMode': 'KNN', 
        'k': 5, 
        'WeightMode': 'HeatKernel'
    })
    L = np.diag(np.sum(S_graph.toarray(), axis=1)) - S_graph.toarray()
    print(f"   Graph constructed with {S_graph.nnz} edges")
    
    # 4. Run RUSLP algorithm
    print("\n4. Running RUSLP algorithm...")
    feature_weights, feature_idx = ruslp(X, n_classes, W, F, G, L, 
                                        alpha, beta, gamma, lambda_val, T, S)
    print(f"   Algorithm completed. Top 10 features: {feature_idx[:10]}")
    
    # 5. Select features and evaluate
    print("\n5. Evaluating feature selection...")
    
    # Test different numbers of selected features
    n_selected_list = [10, 15, 20, 25]
    
    print("\nResults:")
    print("Features\tNMI\t\tACC")
    print("-" * 35)
    
    for n_selected in n_selected_list:
        if n_selected > len(feature_idx):
            continue
            
        # Select features
        selected_features = feature_idx[:n_selected]
        X_selected = X[:, selected_features]
        
        # Run clustering multiple times for stable results
        nmi_scores = []
        acc_scores = []
        
        for i in range(5):  # 5 runs for stability
            labels, _, _, _, _ = litekmeans(X_selected, n_classes, Replicates=1)
            nmi = NMI_sqrt_lei(y, labels)
            acc = ACC_Lei(y, labels)
            nmi_scores.append(nmi)
            acc_scores.append(acc)
        
        avg_nmi = np.mean(nmi_scores)
        avg_acc = np.mean(acc_scores)
        
        print(f"{n_selected}\t\t{avg_nmi:.4f}\t\t{avg_acc:.4f}")
    
    # 6. Compare with all features
    print("\n6. Comparing with all features...")
    
    nmi_scores_all = []
    acc_scores_all = []
    
    for i in range(5):
        labels, _, _, _, _ = litekmeans(X, n_classes, Replicates=1)
        nmi = NMI_sqrt_lei(y, labels)
        acc = ACC_Lei(y, labels)
        nmi_scores_all.append(nmi)
        acc_scores_all.append(acc)
    
    avg_nmi_all = np.mean(nmi_scores_all)
    avg_acc_all = np.mean(acc_scores_all)
    
    print(f"All features\t{avg_nmi_all:.4f}\t\t{avg_acc_all:.4f}")
    
    # 7. Show feature importance
    print("\n7. Top 10 most important features:")
    for i in range(min(10, len(feature_idx))):
        print(f"   Rank {i+1}: Feature {feature_idx[i]} (weight: {feature_weights[feature_idx[i]]:.4f})")
    
    print("\n" + "=" * 50)
    print("Example completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    simple_feature_selection_example()
