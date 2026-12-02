import numpy as np

def kmeans_plus_plus_init(X: np.ndarray, k: int, seed: int = None) -> np.ndarray:
    """
    Initialize k centroids using the K-Means++ algorithm.
    
    Args:
        X: Data points of shape (n_samples, n_features)
        k: Number of centroids to initialize
        seed: Random seed for reproducibility
    
    Returns:
        Centroids of shape (k, n_features)
    """
    n_samples, n_features = X.shape
    np.random.seed(seed)
    idx = np.random.randint(0, n_samples)
    initial_centroids = np.zeros((k, n_features), dtype=float)
    initial_centroids[0] = X[idx]
    def distsquare(x, y):
        return np.sum((x - y)**2)
    for i in range (1, k):
        P = np.zeros(n_samples, dtype=float)
        for j in range (n_samples):
            best_centroid, best_distsquare = -1, np.inf
            for g in range (i):
                d = distsquare(X[j], initial_centroids[g])
                if d < best_distsquare:
                    best_distsquare = d 
                    best_centroid = g
            P[j] = best_distsquare
        P = P/np.sum(P)
        idx = np.random.choice(n_samples, p=P)
        initial_centroids[i] = X[idx]
    return initial_centroids