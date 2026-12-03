import numpy as np

def elbow_wcss(X: np.ndarray, k_values: list, max_iters: int = 100) -> list:
    """
    Compute WCSS (inertia) for each k in k_values using K-Means.

    Args:
        X: Data of shape (n_samples, n_features)
        k_values: List of cluster counts to evaluate
        max_iters: Maximum number of Lloyd iterations

    Returns:
        List of WCSS values (rounded to 4 decimals), one per k
    """
    n_samples, n_features = X.shape
    WCSS = []
    def distsquare(x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        return np.sum((x - y)**2)
    for k in k_values:
        centroid = np.array(X[:k], dtype=float, copy=True)
        pre_lst = [[] for t in range (k)]
        for _ in range (max_iters):
            lst = [[] for t in range (k)]
            for i in range (n_samples):
                best_dist, best_centroid = np.inf, -1
                for j in range (k):
                    d = distsquare(X[i], centroid[j])
                    if d < best_dist:
                        best_centroid = j
                        best_dist = d 
                lst[best_centroid].append(i)
            if pre_lst == lst:
                break
            pre_lst = lst
            for i in range (k):
                if len(lst[i]) != 0:
                    centroid[i] = np.mean(X[lst[i]], axis=0)
        lst = [[] for t in range (k)]
        for i in range (n_samples):
            best_dist, best_centroid = np.inf, -1
            for j in range (k):
                d = distsquare(X[i], centroid[j])
                if d < best_dist:
                    best_centroid = j
                    best_dist = d 
            lst[best_centroid].append(i)
        wcss = sum(distsquare(X[idx], centroid[j]) for j in range(k) for idx in lst[j])
        WCSS.append(round(float(wcss), 4))
    return WCSS