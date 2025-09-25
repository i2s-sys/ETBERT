import numpy as np
from .hungarian import hungarian


def bestMap(L1, L2):
    """
    Permute labels of L2 to match L1 as good as possible
    
    Parameters:
    L1: true labels
    L2: predicted labels
    
    Returns:
    newL2: permuted labels of L2
    """
    L1 = L1.flatten()
    L2 = L2.flatten()
    
    if L1.shape != L2.shape:
        raise ValueError('size(L1) must == size(L2)')
    
    Label1 = np.unique(L1)
    nClass1 = len(Label1)
    Label2 = np.unique(L2)
    nClass2 = len(Label2)
    
    nClass = max(nClass1, nClass2)
    G = np.zeros((nClass, nClass))
    
    for i in range(nClass1):
        for j in range(nClass2):
            G[i, j] = np.sum((L1 == Label1[i]) & (L2 == Label2[j]))
    
    c, t = hungarian(-G)
    newL2 = np.zeros_like(L2)
    
    for i in range(nClass2):
        newL2[L2 == Label2[i]] = Label1[c[i]]
    
    return newL2
