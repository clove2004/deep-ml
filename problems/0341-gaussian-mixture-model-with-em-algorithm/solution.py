import numpy as np

def gmm_e_step(X: np.ndarray, means: np.ndarray, variances: np.ndarray, 
               mixing_coeffs: np.ndarray) -> np.ndarray:
    n_samples, n_components = len(X), len(means)
    N = np.zeros((n_components, n_samples), dtype=float)
    gamma = np.zeros((n_components, n_samples), dtype=float)
    for i in range (n_components):
        N[i] = mixing_coeffs[i] * (1/np.sqrt(2*np.pi*variances[i])) * np.exp(-((X - means[i])**2)/(2*variances[i]))
    gamma = N / np.sum(N, axis=0, keepdims=True)
    return gamma.T

def gmm_m_step(X, gamma):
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


def fit_gmm_1d(X, K, initial_means, initial_variances, initial_weights, n_iterations):
    """
    Fit a 1D Gaussian Mixture Model using the EM algorithm.
    
    Args:
        X: List of data points
        K: Number of mixture components
        initial_means: List of initial means for each component
        initial_variances: List of initial variances for each component
        initial_weights: List of initial mixture weights (should sum to 1)
        n_iterations: Number of EM iterations to run
    
    Returns:
        Dictionary with 'means', 'variances', 'weights' as lists rounded to 4 decimals
    """
    # Your code here
    X = np.asarray(X)
    eps = (10)**(-10)
    means = np.asarray(initial_means)
    variances = np.asarray(initial_variances)
    weights = np.asarray(initial_weights)
    for _ in range (n_iterations):
        variances = np.maximum(variances, eps)
        gamma = gmm_e_step(X, means, variances, weights)
        means_2d, cov_3d, weights = gmm_m_step(X.reshape(-1, 1), gamma)
        means = means_2d.ravel()
        variances = cov_3d.ravel()
    return {
        'means': [round(float(m), 4) for m in means],
        'variances': [round(float(v), 4) for v in variances],
        'weights': [round(float(w), 4) for w in weights]
    }
