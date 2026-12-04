import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    weights = np.asarray(weights, dtype=float).copy()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n_samples = X.shape[0]
    for _ in range (n_epochs):
        if method == 'batch':
            g = (2/n_samples) * X.T @ (X@weights - y)
            weights -= learning_rate * g 
        elif method == 'stochastic':
            for i in range (n_samples):
                g = 2*X[i] * (X[i] @ weights - y[i])
                weights -= learning_rate * g 
        else:
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                Xb, yb = X[start : end], y[start : end]
                g = (2/(end - start))*Xb.T @ (Xb @ weights - yb)
                weights -= learning_rate * g 
    return weights