import numpy as np

def pegasos_kernel_svm(data: np.ndarray, labels: np.ndarray, kernel='linear', lambda_val=0.01, iterations=100, sigma=1.0) -> tuple:
    """
    Train a kernel SVM using the deterministic Pegasos algorithm.
    
    Args:
        data: Training data of shape (n_samples, n_features)
        labels: Labels of shape (n_samples,) with values in {-1, 1}
        kernel: 'linear' or 'rbf'
        lambda_val: Regularization parameter
        iterations: Number of training iterations
        sigma: RBF kernel bandwidth (only used if kernel='rbf')
    
    Returns:
        Tuple of (alphas, bias) where alphas is a list and bias is a float
    """
    # Your code here
    n_samples, n_features = data.shape
    alpha = np.zeros(n_samples, dtype=float)
    bias = 0.0
    def k(j, i):
        if(kernel == 'linear'):
            return np.sum(data[i] * data[j])
        else:
            return np.exp(-(np.sum((data[i] - data[j])**2))/(2 * (sigma ** 2)))
    K = np.zeros((n_samples, n_samples), dtype=float)
    for i in range (n_samples):
        for j in range(n_samples):
            K[j][i] = k(j, i)
    for t in range (1, iterations + 1):
        lr = 1/(lambda_val * t)
        for i in range (n_samples):
            g_i = 0.0
            for j in range (n_samples):
                g_i += alpha[j] * labels[j] * K[j][i]
            g_i = g_i + bias
            if labels[i] * g_i < 1:
                alpha[i] += lr*(1 - lambda_val*alpha[i])
                bias += lr*labels[i]
            else:
                alpha[i] -= lr*lambda_val*alpha[i]
    return alpha.tolist(), bias