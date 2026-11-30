import numpy as np

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    # Your code here
    C = int(np.max(y) + 1)
    n_samples, n_features = X.shape
    weights = np.zeros((C, n_features + 1), dtype=float)
    b = np.ones(n_samples, dtype=float)
    b = b.reshape(-1, 1)
    X = np.concatenate((b, X), axis=1)
    y_onehot = []
    for i in range (n_samples):
        cur = [0.0 for _ in range (C)]
        cur[y[i]] = 1.0
        y_onehot.append(cur)
    y = np.asarray(y_onehot, dtype=float)
    lossed = []
    for _ in range (iterations):
        z = X @ weights.T
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        cross_entropy = -np.sum(np.sum(y*np.log(probs), axis=1))
        lossed.append(round(cross_entropy, 4))
        delta_weights = ((probs - y).T @ X)
        weights = weights - learning_rate * delta_weights
    return np.round(weights, 4), lossed
