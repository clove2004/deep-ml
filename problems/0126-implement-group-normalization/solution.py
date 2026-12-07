import numpy as np

def group_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, num_groups: int, epsilon: float = 1e-5) -> np.ndarray:
    # Your code here
    B, C, H, W = X.shape
    group_size = C // num_groups
    y = np.zeros_like(X, dtype=float)
    for start in range (0, C, group_size):
        end = start + group_size
        group_x = X[:, start:end, :, :]
        mean = np.mean(group_x, axis=(1, 2, 3), keepdims=True)
        var = np.var(group_x, axis=(1, 2, 3), ddof=0, keepdims=True)
        X_standard = (group_x - mean)/np.sqrt(var + epsilon)
        y[:, start:end,:,:] = X_standard
    return y * gamma + beta