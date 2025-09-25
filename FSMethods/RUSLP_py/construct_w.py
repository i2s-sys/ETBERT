import numpy as np
from scipy.sparse import csr_matrix
from .eu_dist2 import EuDist2


def constructW(fea, options=None):
    """
    Construct similarity graph W
    
    Usage:
    W = constructW(fea, options)
    
    fea: Rows of vectors of data points. Each row is x_i
    options: Dictionary with the following fields:
        NeighborMode - 'KNN' or 'Supervised' (default: 'KNN')
        WeightMode - 'Binary', 'HeatKernel', or 'Cosine' (default: 'HeatKernel')
        k - number of nearest neighbors (default: 5)
        t - parameter for HeatKernel (default: auto)
        gnd - ground truth labels for supervised mode
        bSelfConnected - whether to include self-connections (default: False)
    """
    if options is None:
        options = {}
    
    # Set default options
    if 'NeighborMode' not in options:
        options['NeighborMode'] = 'KNN'
    if 'WeightMode' not in options:
        options['WeightMode'] = 'HeatKernel'
    if 'k' not in options:
        options['k'] = 5
    if 'bSelfConnected' not in options:
        options['bSelfConnected'] = False
    
    nSmp = fea.shape[0]
    
    if options['NeighborMode'] == 'Supervised':
        return _constructSupervisedW(fea, options)
    elif options['NeighborMode'] == 'KNN':
        return _constructKNNW(fea, options)
    else:
        raise ValueError('NeighborMode does not exist!')


def _constructSupervisedW(fea, options):
    """Construct supervised similarity graph"""
    if 'gnd' not in options:
        raise ValueError('Label(gnd) should be provided under Supervised NeighborMode!')
    
    gnd = options['gnd']
    if len(gnd) != fea.shape[0]:
        raise ValueError('gnd doesn\'t match with fea!')
    
    nSmp = len(gnd)
    labels = np.unique(gnd)
    nLabel = len(labels)
    
    if options['WeightMode'] == 'Binary':
        if options['k'] > 0:
            G = np.zeros((nSmp, nSmp))
            for i in range(nLabel):
                classIdx = np.where(gnd == labels[i])[0]
                if len(classIdx) > 1:
                    D = EuDist2(fea[classIdx, :], fea[classIdx, :], 0)
                    # Find k nearest neighbors within class
                    for j in range(len(classIdx)):
                        sorted_idx = np.argsort(D[j, :])
                        for k_idx in range(min(options['k'] + 1, len(sorted_idx))):
                            if k_idx < len(sorted_idx):
                                neighbor_idx = classIdx[sorted_idx[k_idx]]
                                G[classIdx[j], neighbor_idx] = 1
            G = np.maximum(G, G.T)
        else:
            G = np.zeros((nSmp, nSmp))
            for i in range(nLabel):
                classIdx = np.where(gnd == labels[i])[0]
                G[np.ix_(classIdx, classIdx)] = 1
    
    elif options['WeightMode'] == 'HeatKernel':
        if 't' not in options:
            # Auto-determine t
            if nSmp > 3000:
                sample_idx = np.random.choice(nSmp, 3000, replace=False)
                D = EuDist2(fea[sample_idx, :])
            else:
                D = EuDist2(fea)
            options['t'] = np.mean(D)
        
        if options['k'] > 0:
            G = np.zeros((nSmp, nSmp))
            for i in range(nLabel):
                classIdx = np.where(gnd == labels[i])[0]
                if len(classIdx) > 1:
                    D = EuDist2(fea[classIdx, :], fea[classIdx, :], 0)
                    D = np.exp(-D / (2 * options['t']**2))
                    G[np.ix_(classIdx, classIdx)] = D
            G = np.maximum(G, G.T)
        else:
            G = np.zeros((nSmp, nSmp))
            for i in range(nLabel):
                classIdx = np.where(gnd == labels[i])[0]
                D = EuDist2(fea[classIdx, :], fea[classIdx, :], 0)
                D = np.exp(-D / (2 * options['t']**2))
                G[np.ix_(classIdx, classIdx)] = D
    
    elif options['WeightMode'] == 'Cosine':
        # Normalize features
        fea_norm = fea / (np.linalg.norm(fea, axis=1, keepdims=True) + 1e-10)
        
        if options['k'] > 0:
            G = np.zeros((nSmp, nSmp))
            for i in range(nLabel):
                classIdx = np.where(gnd == labels[i])[0]
                if len(classIdx) > 1:
                    D = fea_norm[classIdx, :] @ fea_norm[classIdx, :].T
                    # Find k nearest neighbors within class
                    for j in range(len(classIdx)):
                        sorted_idx = np.argsort(-D[j, :])  # Descending order for cosine
                        for k_idx in range(min(options['k'] + 1, len(sorted_idx))):
                            if k_idx < len(sorted_idx):
                                neighbor_idx = classIdx[sorted_idx[k_idx]]
                                G[classIdx[j], neighbor_idx] = D[j, sorted_idx[k_idx]]
            G = np.maximum(G, G.T)
        else:
            G = np.zeros((nSmp, nSmp))
            for i in range(nLabel):
                classIdx = np.where(gnd == labels[i])[0]
                D = fea_norm[classIdx, :] @ fea_norm[classIdx, :].T
                G[np.ix_(classIdx, classIdx)] = D
    
    if not options['bSelfConnected']:
        np.fill_diagonal(G, 0)
    
    return csr_matrix(G)


def _constructKNNW(fea, options):
    """Construct KNN similarity graph"""
    nSmp = fea.shape[0]
    k = options['k']
    
    if k == 0:
        # Complete graph
        return _constructCompleteGraph(fea, options)
    
    if options['WeightMode'] == 'Binary':
        G = np.zeros((nSmp * (k + 1), 3))
        idx = 0
        
        for i in range(nSmp):
            dist = EuDist2(fea[i:i+1, :], fea, 0)
            sorted_idx = np.argsort(dist[0, :])
            
            for j in range(min(k + 1, len(sorted_idx))):
                neighbor_idx = sorted_idx[j]
                G[idx, 0] = i
                G[idx, 1] = neighbor_idx
                G[idx, 2] = 1
                idx += 1
        
        # Create sparse matrix
        rows = G[:idx, 0].astype(int)
        cols = G[:idx, 1].astype(int)
        data = G[:idx, 2]
        W = csr_matrix((data, (rows, cols)), shape=(nSmp, nSmp))
        W = W.maximum(W.T)
        
    elif options['WeightMode'] == 'HeatKernel':
        if 't' not in options:
            if nSmp > 3000:
                sample_idx = np.random.choice(nSmp, 3000, replace=False)
                D = EuDist2(fea[sample_idx, :])
            else:
                D = EuDist2(fea)
            options['t'] = np.mean(D)
        
        G = np.zeros((nSmp * (k + 1), 3))
        idx = 0
        
        for i in range(nSmp):
            dist = EuDist2(fea[i:i+1, :], fea, 0)
            sorted_idx = np.argsort(dist[0, :])
            
            for j in range(min(k + 1, len(sorted_idx))):
                neighbor_idx = sorted_idx[j]
                weight = np.exp(-dist[0, neighbor_idx] / (2 * options['t']**2))
                G[idx, 0] = i
                G[idx, 1] = neighbor_idx
                G[idx, 2] = weight
                idx += 1
        
        # Create sparse matrix
        rows = G[:idx, 0].astype(int)
        cols = G[:idx, 1].astype(int)
        data = G[:idx, 2]
        W = csr_matrix((data, (rows, cols)), shape=(nSmp, nSmp))
        W = W.maximum(W.T)
        
    elif options['WeightMode'] == 'Cosine':
        # Normalize features
        fea_norm = fea / (np.linalg.norm(fea, axis=1, keepdims=True) + 1e-10)
        
        G = np.zeros((nSmp * (k + 1), 3))
        idx = 0
        
        for i in range(nSmp):
            sim = fea_norm[i:i+1, :] @ fea_norm.T
            sorted_idx = np.argsort(-sim[0, :])  # Descending order for cosine
            
            for j in range(min(k + 1, len(sorted_idx))):
                neighbor_idx = sorted_idx[j]
                weight = sim[0, neighbor_idx]
                G[idx, 0] = i
                G[idx, 1] = neighbor_idx
                G[idx, 2] = weight
                idx += 1
        
        # Create sparse matrix
        rows = G[:idx, 0].astype(int)
        cols = G[:idx, 1].astype(int)
        data = G[:idx, 2]
        W = csr_matrix((data, (rows, cols)), shape=(nSmp, nSmp))
        W = W.maximum(W.T)
    
    if not options['bSelfConnected']:
        W.setdiag(0)
    
    return W


def _constructCompleteGraph(fea, options):
    """Construct complete similarity graph"""
    if options['WeightMode'] == 'Binary':
        raise ValueError('Binary weight can not be used for complete graph!')
    elif options['WeightMode'] == 'HeatKernel':
        W = EuDist2(fea, fea, 0)
        W = np.exp(-W / (2 * options['t']**2))
    elif options['WeightMode'] == 'Cosine':
        fea_norm = fea / (np.linalg.norm(fea, axis=1, keepdims=True) + 1e-10)
        W = fea_norm @ fea_norm.T
    
    if not options['bSelfConnected']:
        np.fill_diagonal(W, 0)
    
    W = np.maximum(W, W.T)
    return csr_matrix(W)
