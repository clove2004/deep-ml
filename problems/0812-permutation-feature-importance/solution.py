import numpy as np

def permutation_importance(X, y, weights, bias, permutations):
    """
    Compute permutation feature importance for a linear regression model.

    Args:
        X: 2D array-like of shape (n_samples, n_features)
        y: 1D array-like of shape (n_samples,)
        weights: 1D array-like of shape (n_features,)
        bias: float, the intercept
        permutations: list of length n_features; permutations[j] is a list of
                      permutation index arrays to apply to column j

    Returns:
        List of feature importances (length n_features).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    y_pred = X @ weights + bias
    R2_baseline = 1 - (np.sum((y_pred - y)**2)/np.sum((y - np.mean(y))**2))
    ans = []
    n_samples, n_features = X.shape
    for j in range (n_features):
        sum_r = 0.0
        for perm in permutations[j]:
            X_1 = X.copy()
            X_1[:, j] = X_1[perm, j]
            y_pred = X_1 @ weights + bias
            R2_cur = 1 - (np.sum((y_pred - y)**2)/np.sum((y - np.mean(y))**2))
            sum_r += R2_cur
        ans.append(R2_baseline - (sum_r/len(permutations[j])))
    return ans