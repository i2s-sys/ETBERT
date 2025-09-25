import numpy as np


def L21(X):
    """
    Compute the L_{2,1}-norm of matrix X
    
    Input:
    X: matrix (d x n) (x1', ..., xn')'
    
    Output:
    a = ||x1||_{2} + ... + ||xn||_{2}
    """
    return np.sum(np.sqrt(np.sum(X * X, axis=1)))
