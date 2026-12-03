import numpy as np

def multinomial_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Implements Multinomial Naive Bayes classifier.

    Args:
        X_train: Training count features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test count features (shape: N_test x D)
        alpha: Laplace smoothing parameter

    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    # Your code here
    N_train, D = X_train.shape
    unique_val, counts = np.unique(y_train, return_counts=True)
    P = counts / N_train
    n_unique = len(unique_val)
    P_likelihood = np.zeros((D, n_unique), dtype=float)
    for i in range (n_unique):
        c = unique_val[i]
        idc = np.where(y_train == c)[0]
        N_c = np.sum(X_train[idc], axis=0)
        su = np.sum(N_c)
        for j in range (D):
            P_likelihood[j][i] =  (N_c[j] + alpha)/(su + alpha*D)
            
    scores = np.log(P) + X_test @ np.log(P_likelihood)
    y_pred = unique_val[np.argmax(scores, axis=1)]
    return y_pred

