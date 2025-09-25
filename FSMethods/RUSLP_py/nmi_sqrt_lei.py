import numpy as np


def NMI_sqrt_lei(L1, L2):
    """
    Calculate mutual information divided by sqrt(H1*H2)
    
    Parameters:
    L1: first label vector
    L2: second label vector
    
    Returns:
    NMI_sqrt: normalized mutual information using sqrt normalization
    """
    L1 = L1.flatten()
    L2 = L2.flatten()
    
    if L1.shape != L2.shape:
        raise ValueError('size(L1) must == size(L2)')
    
    Label = np.unique(L1)
    nClass = len(Label)
    
    Label2 = np.unique(L2)
    nClass2 = len(Label2)
    
    if nClass2 < nClass:
        # Smooth
        L1 = np.concatenate([L1, Label])
        L2 = np.concatenate([L2, Label])
    elif nClass2 > nClass:
        # Smooth
        L1 = np.concatenate([L1, Label2])
        L2 = np.concatenate([L2, Label2])
    
    # Recalculate after smoothing
    Label = np.unique(L1)
    nClass = len(Label)
    
    G = np.zeros((nClass, nClass))
    for i in range(nClass):
        for j in range(nClass):
            G[i, j] = np.sum((L1 == Label[i]) & (L2 == Label[j]))
    
    sumG = np.sum(G)
    
    P1 = np.sum(G, axis=1)
    P1 = P1 / sumG
    P2 = np.sum(G, axis=0)
    P2 = P2 / sumG
    
    if np.sum(P1 == 0) > 0 or np.sum(P2 == 0) > 0:
        # Smooth
        raise ValueError('Smooth fail!')
    else:
        H1 = -np.sum(P1 * np.log2(P1 + 1e-10))
        H2 = -np.sum(P2 * np.log2(P2 + 1e-10))
        P12 = G / sumG
        PPP = P12 / (P2[np.newaxis, :] + 1e-10) / (P1[:, np.newaxis] + 1e-10)
        PPP[np.abs(PPP) < 1e-12] = 1
        MI = np.sum(P12 * np.log2(PPP + 1e-10))
        # NMI_sqrt = MI / sqrt(H1*H2)
        NMI_sqrt = MI / np.sqrt(H1 * H2 + 1e-10)
        # Why complex?
        NMI_sqrt = np.real(NMI_sqrt)
    
    return NMI_sqrt
