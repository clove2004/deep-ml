import numpy as np

def layer_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """
    Perform Layer Normalization.
    """
    # Your code here
    B, T, D = X.shape
    mean = np.mean(X, axis=-1, keepdims=True)
    var = np.var(X, axis=-1, ddof = 0, keepdims=True)
    y = (X - mean)/np.sqrt(var + epsilon)
    return y*gamma + beta