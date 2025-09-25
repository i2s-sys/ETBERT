import numpy as np
from sklearn.cluster import KMeans


def litekmeans(X, k, **kwargs):
    """
    K-means clustering, accelerated by sklearn implementation.
    
    Parameters:
    X: data matrix (n_samples, n_features)
    k: number of clusters
    **kwargs: additional parameters for KMeans
    
    Returns:
    label: cluster labels
    center: cluster centers
    """
    # Set default parameters
    max_iter = kwargs.get('MaxIter', 100)
    replicates = kwargs.get('Replicates', 1)
    distance = kwargs.get('Distance', 'sqeuclidean')
    
    if distance == 'cosine':
        # Normalize data for cosine distance
        X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
        kmeans = KMeans(n_clusters=k, max_iter=max_iter, n_init=replicates, 
                       random_state=42, algorithm='full')
        kmeans.fit(X_norm)
        center = kmeans.cluster_centers_
        # Normalize centers
        center = center / (np.linalg.norm(center, axis=1, keepdims=True) + 1e-10)
    else:
        kmeans = KMeans(n_clusters=k, max_iter=max_iter, n_init=replicates, 
                       random_state=42, algorithm='full')
        kmeans.fit(X)
        center = kmeans.cluster_centers_
    
    label = kmeans.labels_
    
    # Check convergence
    bCon = kmeans.n_iter_ < max_iter
    
    # Calculate sum of distances
    if distance == 'sqeuclidean':
        distances = np.sum((X - center[label])**2, axis=1)
    else:  # cosine
        distances = 1 - np.sum(X * center[label], axis=1)
    
    sumD = np.zeros(k)
    for i in range(k):
        sumD[i] = np.sum(distances[label == i])
    
    return label, center, bCon, sumD, distances
