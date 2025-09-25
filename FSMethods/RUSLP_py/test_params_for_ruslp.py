import numpy as np
import os
from .ruslp import ruslp
from .construct_w import constructW
from .litekmeans import litekmeans
from .nmi_max_lei import NMI_max_lei
from .nmi_sqrt_lei import NMI_sqrt_lei
from .acc_lei import ACC_Lei


def test_params_for_ruslp(dataset_name='ORL_32x32', data_path='datasets/'):
    """
    Test RUSLP algorithm with different parameter combinations
    
    Parameters:
    dataset_name: name of the dataset to test
    data_path: path to the dataset folder
    """
    # Load dataset
    dataset_path = os.path.join(data_path, f'{dataset_name}.mat')
    if not os.path.exists(dataset_path):
        print(f"Dataset {dataset_path} not found!")
        return
    
    # Load data (assuming .mat file format)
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
    nSmp, mFea = fea.shape
    nClass = len(np.unique(gnd))
    
    # Test clustering with all features first
    print(f"Clustering using all the {fea.shape[1]} features...")
    label_all, _, _, _, _ = litekmeans(fea, nClass, Replicates=20)
    MIhat_all = NMI_sqrt_lei(gnd, label_all)
    print(f"Clustering MIhat: {MIhat_all:.4f}")
    
    # Parameter ranges
    alpha = [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
    beta = [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
    gamma = [100]  # Fixed gamma
    lambda_vals = [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
    
    T = 50
    S = 50
    c = nClass
    
    # Initialize matrices
    W = np.random.rand(mFea, nClass)
    F = np.random.rand(nClass, c)
    G = np.random.rand(nSmp, c)
    
    # Construct similarity graph
    S_graph = constructW(fea)
    L = np.diag(np.sum(S_graph.toarray(), axis=1)) - S_graph.toarray()
    
    # Create results directory
    if not os.path.exists(dataset_name):
        os.makedirs(dataset_name)
    
    # Feature number candidates
    if mFea >= 300:
        FeaNumCandi = [50, 100, 150, 200, 250, 300]
    else:
        FeaNumCandi = [50, 80, 110, 140, 170, 200]
    
    # Initialize best results
    bestNMI_max = np.zeros(len(FeaNumCandi))
    bestNMI_sqrt = np.zeros(len(FeaNumCandi))
    bestACC = np.zeros(len(FeaNumCandi))
    
    bestsNMI_max = np.zeros(len(FeaNumCandi))
    bestsNMI_sqrt = np.zeros(len(FeaNumCandi))
    bestsACC = np.zeros(len(FeaNumCandi))
    
    print(f"class_num={nClass}, num_kmeans={nKmeans}")
    
    # Test different parameter combinations
    for al in alpha:
        for be in beta:
            for lam in lambda_vals:
                print(f'al={al}, be={be}, gam={gamma[0]}, lam={lam}')
                
                # Run RUSLP algorithm
                try:
                    feature_weights, feature_idx = ruslp(fea, nClass, W, F, G, L, al, be, gamma[0], lam, T, S)
                    
                    # Save feature indices
                    result_path = os.path.join(dataset_name, f'feaIdx_al={al}_be={be}_gam={gamma[0]}_lam={lam}.npy')
                    np.save(result_path, feature_idx)
                    
                    # Test different numbers of selected features
                    for feaIdx in range(len(FeaNumCandi)):
                        feaNum = FeaNumCandi[feaIdx]
                        if feaNum > len(feature_idx):
                            continue
                            
                        newfea = fea[:, feature_idx[:feaNum]]
                        
                        # Run clustering multiple times
                        arrNMI_max = np.zeros(nKmeans)
                        arrNMI_sqrt = np.zeros(nKmeans)
                        arrACC = np.zeros(nKmeans)
                        
                        for i in range(nKmeans):
                            label, _, _, _, _ = litekmeans(newfea, nClass, Replicates=1)
                            arrNMI_max[i] = NMI_max_lei(gnd, label)
                            arrNMI_sqrt[i] = NMI_sqrt_lei(gnd, label)
                            arrACC[i] = ACC_Lei(gnd, label)
                        
                        # Calculate mean and std
                        mNMI_max = np.mean(arrNMI_max)
                        sNMI_max = np.std(arrNMI_max)
                        mNMI_sqrt = np.mean(arrNMI_sqrt)
                        sNMI_sqrt = np.std(arrNMI_sqrt)
                        mACC = np.mean(arrACC)
                        sACC = np.std(arrACC)
                        
                        # Update best results
                        if mNMI_sqrt > bestNMI_sqrt[feaIdx]:
                            bestNMI_sqrt[feaIdx] = mNMI_sqrt
                            bestsNMI_sqrt[feaIdx] = sNMI_sqrt
                        
                        if mACC > bestACC[feaIdx]:
                            bestACC[feaIdx] = mACC
                            bestsACC[feaIdx] = sACC
                        
                        if mNMI_max > bestNMI_max[feaIdx]:
                            bestNMI_max[feaIdx] = mNMI_max
                            bestsNMI_max[feaIdx] = sNMI_max
                
                except Exception as e:
                    print(f"Error with parameters al={al}, be={be}, lam={lam}: {e}")
                    continue
    
    # Save best results
    result_path = os.path.join(dataset_name, f'best_result_{dataset_name}_RUSLP.npy')
    np.savez(result_path, 
             FeaNumCandi=FeaNumCandi,
             bestNMI_sqrt=bestNMI_sqrt,
             bestsNMI_sqrt=bestsNMI_sqrt,
             bestACC=bestACC,
             bestsACC=bestsACC,
             bestNMI_max=bestNMI_max,
             bestsNMI_max=bestsNMI_max)
    
    print("Parameter testing completed!")
    print("Best NMI_sqrt results:")
    for i, feaNum in enumerate(FeaNumCandi):
        print(f"  {feaNum} features: {bestNMI_sqrt[i]:.4f} ± {bestsNMI_sqrt[i]:.4f}")
    
    print("Best ACC results:")
    for i, feaNum in enumerate(FeaNumCandi):
        print(f"  {feaNum} features: {bestACC[i]:.4f} ± {bestsACC[i]:.4f}")


if __name__ == "__main__":
    test_params_for_ruslp()
