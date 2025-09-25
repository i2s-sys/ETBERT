"""
Dataset loading utilities for RUSLP

This module provides functions to load various datasets for testing the RUSLP algorithm.
"""

import numpy as np
import os
from sklearn.datasets import load_digits, load_wine, load_breast_cancer, make_blobs
from sklearn.preprocessing import StandardScaler


def load_synthetic_dataset(n_samples=300, n_features=100, n_classes=5, noise_level=0.1):
    """
    Create synthetic dataset for testing
    
    Parameters:
    n_samples: number of samples
    n_features: number of features  
    n_classes: number of classes
    noise_level: noise level for non-informative features
    
    Returns:
    X: feature matrix
    y: true labels
    informative_features: indices of truly informative features
    """
    # Generate informative features
    n_informative = min(20, n_features // 3)  # 1/3 of features are informative
    X_informative, y = make_blobs(n_samples=n_samples, centers=n_classes, 
                                 n_features=n_informative, random_state=42)
    y = y.astype(int)  # Ensure labels are integers
    
    # Add noise features
    X_noise = np.random.randn(n_samples, n_features - n_informative) * noise_level
    
    # Combine and shuffle features
    X = np.hstack([X_informative, X_noise])
    feature_order = np.random.permutation(n_features)
    X = X[:, feature_order]
    
    # Track which features are informative
    informative_features = feature_order[:n_informative]
    
    return X, y, informative_features


def load_sklearn_dataset(dataset_name='digits'):
    """
    Load sklearn datasets
    
    Parameters:
    dataset_name: name of the dataset ('digits', 'wine', 'breast_cancer')
    
    Returns:
    X: feature matrix (standardized)
    y: true labels
    """
    if dataset_name == 'digits':
        data = load_digits()
        X, y = data.data, data.target
    elif dataset_name == 'wine':
        data = load_wine()
        X, y = data.data, data.target
    elif dataset_name == 'breast_cancer':
        data = load_breast_cancer()
        X, y = data.data, data.target
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Ensure labels are integers
    y = y.astype(int)
    
    return X, y


def load_mat_dataset(dataset_path, feature_key='fea', label_key='gnd'):
    """
    Load .mat dataset file
    
    Parameters:
    dataset_path: path to .mat file
    feature_key: key for features in .mat file
    label_key: key for labels in .mat file
    
    Returns:
    X: feature matrix
    y: true labels
    """
    try:
        from scipy.io import loadmat
        data = loadmat(dataset_path)
        
        if feature_key not in data:
            raise KeyError(f"Key '{feature_key}' not found in .mat file")
        if label_key not in data:
            raise KeyError(f"Key '{label_key}' not found in .mat file")
        
        X = data[feature_key]
        y = data[label_key].flatten()
        
        # Standardize features
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
        # Ensure labels are integers
        y = y.astype(int)
        
        return X, y
        
    except ImportError:
        raise ImportError("scipy is required to load .mat files. Install with: pip install scipy")
    except Exception as e:
        raise Exception(f"Error loading .mat file: {e}")


def get_dataset_info(X, y):
    """
    Get basic information about a dataset
    
    Parameters:
    X: feature matrix
    y: true labels
    
    Returns:
    info: dictionary with dataset information
    """
    info = {
        'n_samples': X.shape[0],
        'n_features': X.shape[1],
        'n_classes': len(np.unique(y)),
        'class_distribution': np.bincount(y),
        'feature_range': (np.min(X), np.max(X)),
        'feature_mean': np.mean(X),
        'feature_std': np.std(X)
    }
    return info


def print_dataset_info(dataset_name, X, y):
    """
    Print dataset information
    
    Parameters:
    dataset_name: name of the dataset
    X: feature matrix
    y: true labels
    """
    info = get_dataset_info(X, y)
    
    print(f"Dataset: {dataset_name}")
    print(f"  Samples: {info['n_samples']}")
    print(f"  Features: {info['n_features']}")
    print(f"  Classes: {info['n_classes']}")
    print(f"  Class distribution: {info['class_distribution']}")
    print(f"  Feature range: [{info['feature_range'][0]:.3f}, {info['feature_range'][1]:.3f}]")
    print(f"  Feature mean: {info['feature_mean']:.3f}")
    print(f"  Feature std: {info['feature_std']:.3f}")


def create_datasets_folder():
    """
    Create datasets folder and download example datasets if needed
    """
    if not os.path.exists('datasets'):
        os.makedirs('datasets')
        print("Created 'datasets' folder")
        print("You can place your .mat files in this folder")


if __name__ == "__main__":
    # Test dataset loading functions
    print("Testing dataset loading functions...")
    
    # Test synthetic dataset
    print("\n1. Synthetic Dataset:")
    X_syn, y_syn, info_features = load_synthetic_dataset()
    print_dataset_info("Synthetic", X_syn, y_syn)
    print(f"  Informative features: {len(info_features)}")
    
    # Test sklearn datasets
    print("\n2. Sklearn Datasets:")
    for dataset_name in ['digits', 'wine']:
        try:
            X, y = load_sklearn_dataset(dataset_name)
            print_dataset_info(dataset_name, X, y)
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
    
    # Create datasets folder
    print("\n3. Creating datasets folder...")
    create_datasets_folder()
    
    print("\nDataset loading functions tested successfully!")
