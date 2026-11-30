import numpy as np

def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
    """
    Compute the RBF (Gaussian) kernel matrix between X1 and X2.
    
    Args:
        X1: First set of samples with shape (n1, d)
        X2: Second set of samples with shape (n2, d)
        gamma: Kernel coefficient (controls kernel width)
    
    Returns:
        Kernel matrix of shape (n1, n2)
    """
    # Your code here
    n1, d = X1.shape
    n2, d = X2.shape
    ker = np.zeros((n1, n2), dtype=float)
    for i in range (n1):
        for j in range (n2):
            ker[i][j] = gamma * np.sum((X1[i] - X2[j])**2)
    ker = np.exp(-ker)
    return ker