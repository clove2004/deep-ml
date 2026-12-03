import numpy as np

def gmm_e_step(X: np.ndarray, means: np.ndarray, variances: np.ndarray, 
               mixing_coeffs: np.ndarray) -> np.ndarray:
    """
    Compute the E-step of Gaussian Mixture Model.
    
    Args:
        X: Data points of shape (n_samples,)
        means: Component means of shape (n_components,)
        variances: Component variances of shape (n_components,)
        mixing_coeffs: Mixing coefficients of shape (n_components,)
    
    Returns:
        Responsibility matrix of shape (n_samples, n_components)
    """
    n_samples, n_components = len(X), len(means)
    N = np.zeros((n_components, n_samples), dtype=float)
    gamma = np.zeros((n_components, n_samples), dtype=float)
    for i in range (n_components):
        N[i] = mixing_coeffs[i] * (1/np.sqrt(2*np.pi*variances[i])) * np.exp(-((X - means[i])**2)/(2*variances[i]))
    gamma = N / np.sum(N, axis=0, keepdims=True)
    return gamma.T