import numpy as np
from scipy.sparse import spdiags
from scipy.linalg import svd
from .l21 import L21


def ruslp(X, m, W, F, G, L, lambda1, lambda2, lambda3, lambda4, ITER1, ITER2):
    """
    RUSLP: Robust Unsupervised Feature Selection with Local Preserving
    
    This code is for the algorithm described in "Orthogonally constrained
    Matrix Factorization for Robust Unsupervised Feature Selection with Local
    Preserving"
    
    Problem:
    min_W,b,B,E ||XW + b1' - GF'||^2,1 + lambda1 * Tr(W'X'L'XW) + lambda2 * ||W||_21
    s.t. B'B = I, E'E = I, E>=0
    
    Input:
    X: the data matrix
    G: the encoding matrix 
    F: the orthogonal basis matrix
    W: the feature selection matrix 
    
    Output:
    feature_idx: indices of selected features
    """
    n, d = X.shape
    d2 = np.ones(d)
    d3 = np.ones(n)
    
    # Center the data
    X = X - np.mean(X, axis=0)
    
    # Initialize variables
    H = np.random.rand(*G.shape)
    Y = np.random.rand(n, m)
    b = np.zeros(m)
    XX = X.T @ X
    obj = np.zeros(50)
    
    for iter in range(ITER1):
        # Record objective value
        obj[iter] = L21(X @ W - G @ F.T) + lambda1 * np.trace(W.T @ X.T @ L @ X @ W) + lambda2 * L21(W)
        
        iter2 = 1
        E = X @ W + np.ones((n, 1)) @ b.reshape(1, -1) - G @ F.T
        
        while iter2 <= ITER2:
            # Updating G, H
            G = (lambda4 * X @ W @ F - lambda4 * E @ F + 2 * lambda3 * H + Y @ F) @ np.linalg.inv(2 * lambda3 * np.eye(m) + lambda4 * F.T @ F)
            H = 0.5 * (G + np.abs(G))
            iter2 += 1
        
        # Updating F
        AB = G.T @ (X @ W + np.ones((n, 1)) @ b.reshape(1, -1) - E + Y/lambda4)
        U, S, Vt = svd(AB.T, full_matrices=False)
        F = U @ Vt
        
        # Updating W
        EB = G @ F.T
        D2 = spdiags(d2, 0, d, d).toarray()
        W = np.linalg.inv(2 * lambda1 * X.T @ L @ X + lambda4 * XX + 2 * lambda2 * D2) @ (X.T @ (lambda4 * E + lambda4 * EB - np.ones((n, 1)) @ b.reshape(1, -1) - Y))
        d2 = 1.0 / (2 * (np.sqrt(np.sum(W * W, axis=1) + 1e-10)))
        
        # Updating E
        J = X @ W + np.ones((n, 1)) @ b.reshape(1, -1) - G @ F.T + Y/lambda4
        D3 = spdiags(d3, 0, n, n).toarray()
        E = np.linalg.inv(2 * D3 + lambda4 * np.eye(n)) @ (lambda4 * J)
        d3 = 1.0 / (2 * (np.sqrt(np.sum(E * E, axis=1) + 1e-10)))
        
        # Updating Y
        Y = Y + lambda4 * (E - (X @ W + np.ones((n, 1)) @ b.reshape(1, -1) - G @ F.T))
    
    # Sort features by importance
    feature_weights = np.sum(W * W, axis=1)
    feature_idx = np.argsort(feature_weights)[::-1]  # Descending order
    
    return feature_weights, feature_idx
