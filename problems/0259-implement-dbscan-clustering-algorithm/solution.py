import numpy as np

def dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """
    Implement DBSCAN clustering algorithm.
    
    Parameters:
    - X: 2D numpy array of shape (n_samples, n_features)
    - eps: Maximum distance between two samples to be considered neighbors
    - min_samples: Minimum number of samples in a neighborhood for a core point
    
    Returns:
    - labels: 1D numpy array of cluster labels (-1 for noise points)
    """
    # Your code here
    def ok(x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        if np.sum((x - y)**2) <= eps*eps:
            return True 
        return False
    n_samples, n_features = X.shape
    lst = [[] for _ in range (n_samples)]
    okcorepoint = np.zeros(n_samples, dtype=bool)
    for i in range (n_samples):
        for j in range (n_samples):
            if ok(X[i], X[j]):
                lst[i].append(j)
        if len(lst[i]) >= min_samples:
            okcorepoint[i] = True
    ans = np.full(n_samples, -1, dtype=int)
    k = 0
    def dfs(i):
        for j in lst[i]:
            if ans[j] == -1:
                ans[j] = ans[i]
                if okcorepoint[j]:
                    dfs(j)
    for i in range (n_samples):
        if okcorepoint[i] == True and ans[i] == -1:
            ans[i] = k
            k += 1
            dfs(i)
    return ans