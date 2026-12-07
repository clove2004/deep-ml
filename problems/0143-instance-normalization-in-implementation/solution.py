import numpy as np

def instance_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """
    Perform Instance Normalization over a 4D tensor X of shape (B, C, H, W).
    gamma: scale parameter of shape (C,)
    beta: shift parameter of shape (C,)
    epsilon: small value for numerical stability
    Returns: normalized array of same shape as X
    """
    # TODO: Implement Instance Normalization
    B, C, H, W = X.shape
    y = np.zeros_like(X)
    for i in range (B):
        for j in range (C):
            x = X[i, j, :, :]
            mean = np.mean(x, keepdims=True)
            var = np.var(x, keepdims=True)
            x_standard = (x - mean)/np.sqrt(var + epsilon)
            y[i][j] = x_standard
    return y*gamma + beta