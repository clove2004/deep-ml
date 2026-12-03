import numpy as np

def gmm_m_step(X, gamma):
    """
    Perform the M-step of the EM algorithm for Gaussian Mixture Model.
    
    Args:
        X: Data points, shape (N, D)
        gamma: Responsibilities from E-step, shape (N, K)
    
    Returns:
        tuple: (means, covariances, mixing_coeffs)
            - means: Updated component means, shape (K, D)
            - covariances: Updated component covariances, shape (K, D, D)
            - mixing_coeffs: Updated mixing coefficients, shape (K,)
    """
    # Your code here
    X = np.asarray(X, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    n, k = gamma.shape
    n, D = X.shape
    N = np.sum(gamma, axis=0)
    mixing_coeffs = N/n
    mean = np.zeros((k, D), dtype=float)
    for i in range (k):
        c = np.zeros(D, dtype=float)
        for j in range (n):
            c += X[j] * gamma[j][i]
        mean[i] = c / N[i]
    cov = np.zeros((k, D, D), dtype=float)
    for i in range (k):
        c = np.zeros((D, D), dtype=float)
        for j in range (n):
            diff = (X[j] - mean[i]).reshape(D, 1)
            c += gamma[j][i] * diff @ diff.T
        cov[i] = c / N[i]
    return mean, cov, mixing_coeffs