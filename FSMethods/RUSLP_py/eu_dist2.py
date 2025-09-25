import numpy as np


def EuDist2(fea_a, fea_b=None, bSqrt=1):
    """
    Efficiently Compute the Euclidean Distance Matrix by Exploring the
    NumPy matrix operations.
    
    D = EuDist2(fea_a, fea_b)
    fea_a:    nSample_a * nFeature
    fea_b:    nSample_b * nFeature
    D:      nSample_a * nSample_a
         or  nSample_a * nSample_b
    
    Examples:
        a = np.random.rand(500, 10)
        b = np.random.rand(1000, 10)
        
        A = EuDist2(a)  # A: 500*500
        D = EuDist2(a, b)  # D: 500*1000
    """
    if fea_b is None:
        aa = np.sum(fea_a * fea_a, axis=1)
        ab = fea_a @ fea_a.T
        
        D = aa[:, np.newaxis] + aa[np.newaxis, :] - 2 * ab
        D[D < 0] = 0
        if bSqrt:
            D = np.sqrt(D)
        D = np.maximum(D, D.T)
    else:
        aa = np.sum(fea_a * fea_a, axis=1)
        bb = np.sum(fea_b * fea_b, axis=1)
        ab = fea_a @ fea_b.T
        
        D = aa[:, np.newaxis] + bb[np.newaxis, :] - 2 * ab
        D[D < 0] = 0
        if bSqrt:
            D = np.sqrt(D)
    
    return D
