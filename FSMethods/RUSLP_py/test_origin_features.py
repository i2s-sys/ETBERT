import numpy as np
import os
from .litekmeans import litekmeans
from .nmi_max_lei import NMI_max_lei
from .nmi_sqrt_lei import NMI_sqrt_lei
from .acc_lei import ACC_Lei


def test_origin_features(dataset_name='Jaffe', data_path='datasets/'):
    """
    Test clustering performance using all original features
    
    Parameters:
    dataset_name: name of the dataset to test
    data_path: path to the dataset folder
    """
    # Load dataset
    dataset_path = os.path.join(data_path, f'{dataset_name}.mat')
    if not os.path.exists(dataset_path):
        print(f"Dataset {dataset_path} not found!")
        return
    
    # Load data
    try:
        from scipy.io import loadmat
        data = loadmat(dataset_path)
        fea = data['fea']  # features
        gnd = data['gnd'].flatten()  # ground truth labels
    except:
        print(f"Error loading dataset {dataset_path}")
        return
    
    print(f"Dataset: {dataset_name}")
    print(f"Data shape: {fea.shape}")
    print(f"Number of classes: {len(np.unique(gnd))}")
    
    # Setup parameters
    nKmeans = 20
    nClass = len(np.unique(gnd))
    
    # Test clustering with all features
    print(f"Testing clustering with all {fea.shape[1]} features...")
    
    arrNMI_max = np.zeros(nKmeans)
    arrNMI_sqrt = np.zeros(nKmeans)
    arrACC = np.zeros(nKmeans)
    
    for i in range(nKmeans):
        label, _, _, _, _ = litekmeans(fea, nClass, Replicates=1)
        arrNMI_max[i] = NMI_max_lei(gnd, label)
        arrNMI_sqrt[i] = NMI_sqrt_lei(gnd, label)
        arrACC[i] = ACC_Lei(gnd, label)
    
    # Calculate statistics
    mNMI_max = np.mean(arrNMI_max)
    sNMI_max = np.std(arrNMI_max)
    mNMI_sqrt = np.mean(arrNMI_sqrt)
    sNMI_sqrt = np.std(arrNMI_sqrt)
    mACC = np.mean(arrACC)
    sACC = np.std(arrACC)
    
    print("\nResults with all features:")
    print(f"NMI_max: {mNMI_max:.4f} ± {sNMI_max:.4f}")
    print(f"NMI_sqrt: {mNMI_sqrt:.4f} ± {sNMI_sqrt:.4f}")
    print(f"ACC: {mACC:.4f} ± {sACC:.4f}")
    
    return {
        'NMI_max': (mNMI_max, sNMI_max),
        'NMI_sqrt': (mNMI_sqrt, sNMI_sqrt),
        'ACC': (mACC, sACC)
    }


if __name__ == "__main__":
    test_origin_features()
