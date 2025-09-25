# RUSLP Python Implementation

This is a Python implementation of the RUSLP (Robust Unsupervised Feature Selection with Local Preserving) algorithm, converted from the original MATLAB code.

## Overview

RUSLP is an unsupervised feature selection algorithm based on orthogonally constrained matrix factorization with local preserving. It aims to select the most discriminative features while preserving the local geometric structure of the data.

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. The package can be used directly by importing the modules.

## Quick Start

### Basic Usage

```python
import numpy as np
from ruslp import ruslp
from construct_w import constructW
from litekmeans import litekmeans
from nmi_sqrt_lei import NMI_sqrt_lei
from acc_lei import ACC_Lei

# Load your data
X = np.random.rand(100, 50)  # 100 samples, 50 features
y = np.random.randint(0, 5, 100)  # 5 classes

# Initialize parameters
n_classes = len(np.unique(y))
alpha = 1.0      # Local preserving parameter
beta = 1.0       # Sparsity parameter  
gamma = 100.0    # Orthogonal constraint parameter
lambda_val = 1.0 # Regularization parameter
T = 50          # Outer iterations
S = 50          # Inner iterations

# Initialize matrices
W = np.random.rand(X.shape[1], n_classes)
F = np.random.rand(n_classes, n_classes)
G = np.random.rand(X.shape[0], n_classes)

# Construct similarity graph
S_graph = constructW(X, {'NeighborMode': 'KNN', 'k': 5, 'WeightMode': 'HeatKernel'})
L = np.diag(np.sum(S_graph.toarray(), axis=1)) - S_graph.toarray()

# Run RUSLP algorithm
feature_weights, feature_idx = ruslp(X, n_classes, W, F, G, L, 
                                    alpha, beta, gamma, lambda_val, T, S)

# Select top features
n_selected = 20
selected_features = feature_idx[:n_selected]
X_selected = X[:, selected_features]

# Evaluate with clustering
labels, _, _, _, _ = litekmeans(X_selected, n_classes)
nmi = NMI_sqrt_lei(y, labels)
acc = ACC_Lei(y, labels)

print(f"NMI: {nmi:.4f}")
print(f"ACC: {acc:.4f}")
```

### Using the Example Script

Run the complete example:

```bash
python example_feature_selection.py
```

This will demonstrate feature selection on both synthetic and real datasets.

## API Reference

### Core Functions

#### `ruslp(X, m, W, F, G, L, lambda1, lambda2, lambda3, lambda4, ITER1, ITER2)`

Main RUSLP algorithm for feature selection.

**Parameters:**
- `X`: Data matrix (n_samples, n_features)
- `m`: Number of clusters
- `W`: Feature selection matrix (initialized randomly)
- `F`: Orthogonal basis matrix (initialized randomly)
- `G`: Encoding matrix (initialized randomly)
- `L`: Laplacian matrix from similarity graph
- `lambda1`: Local preserving parameter
- `lambda2`: Sparsity parameter
- `lambda3`: Orthogonal constraint parameter
- `lambda4`: Regularization parameter
- `ITER1`: Number of outer iterations
- `ITER2`: Number of inner iterations

**Returns:**
- `feature_weights`: Weights of all features
- `feature_idx`: Indices sorted by feature importance

#### `constructW(fea, options)`

Construct similarity graph for local preserving.

**Parameters:**
- `fea`: Feature matrix
- `options`: Dictionary with graph construction parameters

**Options:**
- `NeighborMode`: 'KNN' or 'Supervised' (default: 'KNN')
- `WeightMode`: 'Binary', 'HeatKernel', or 'Cosine' (default: 'HeatKernel')
- `k`: Number of nearest neighbors (default: 5)
- `t`: Parameter for HeatKernel (default: auto)
- `gnd`: Ground truth labels for supervised mode
- `bSelfConnected`: Whether to include self-connections (default: False)

### Evaluation Functions

#### `NMI_sqrt_lei(L1, L2)`
Calculate normalized mutual information using sqrt normalization.

#### `NMI_max_lei(L1, L2)`
Calculate normalized mutual information using max normalization.

#### `ACC_Lei(gnd, res)`
Calculate clustering accuracy.

#### `litekmeans(X, k, **kwargs)`
K-means clustering implementation.

## File Structure

```
RUSLP_py/
├── __init__.py                 # Package initialization
├── ruslp.py                    # Main RUSLP algorithm
├── construct_w.py              # Graph construction
├── litekmeans.py               # K-means clustering
├── mutual_info.py              # Mutual information calculation
├── nmi_max_lei.py              # NMI with max normalization
├── nmi_sqrt_lei.py             # NMI with sqrt normalization
├── acc_lei.py                  # Accuracy calculation
├── best_map.py                 # Label matching
├── hungarian.py                # Hungarian algorithm
├── eu_dist2.py                 # Euclidean distance calculation
├── l21.py                      # L2,1 norm calculation
├── test_params_for_ruslp.py   # Parameter testing
├── test_origin_features.py     # Baseline testing
├── example_feature_selection.py # Complete example
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Parameters Tuning

The RUSLP algorithm has several important parameters:

1. **alpha (lambda1)**: Controls local preserving. Higher values emphasize local structure preservation.
2. **beta (lambda2)**: Controls sparsity. Higher values lead to more sparse feature selection.
3. **gamma (lambda3)**: Controls orthogonal constraints. Usually set to 100.
4. **lambda_val (lambda4)**: Regularization parameter. Usually set to 1.

Typical parameter ranges:
- alpha: [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
- beta: [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
- gamma: [100] (usually fixed)
- lambda_val: [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]

## Testing

Run parameter testing on a dataset:

```python
from test_params_for_ruslp import test_params_for_ruslp
test_params_for_ruslp('ORL_32x32', 'datasets/')
```

Test baseline performance with all features:

```python
from test_origin_features import test_origin_features
test_origin_features('Jaffe', 'datasets/')
```

## Notes

- The algorithm is designed for unsupervised feature selection
- It works best with datasets that have clear local structure
- Parameter tuning is important for optimal performance
- The algorithm can be computationally intensive for large datasets

## Citation

If you use this implementation, please cite the original paper:

"Orthogonally constrained Matrix Factorization for Robust Unsupervised Feature Selection with Local Preserving"
