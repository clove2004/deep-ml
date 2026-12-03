import numpy as np

def lda_predict(X_train, y_train, X_test):
    """
    Fit a binary LDA classifier on (X_train, y_train) and predict labels for X_test.

    Args:
        X_train: array-like of shape (n_samples, n_features)
        y_train: array-like of shape (n_samples,) with values in {0, 1}
        X_test:  array-like of shape (n_test, n_features)

    Returns:
        List[int] of predicted labels (0 or 1) for each row in X_test.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test)
    id0 = np.where(y_train == 0)[0]
    id1 = np.where(y_train == 1)[0]
    X_train0, X_train1 = X_train[id0], X_train[id1]
    mean0, mean1 = np.mean(X_train0, axis=0), np.mean(X_train1, axis=0)

    S = (X_train0 - mean0).T @ (X_train0 - mean0) + (X_train1 - mean1).T @ (X_train1 - mean1)
    w = np.linalg.inv(S) @ (mean1 - mean0)
    c = np.dot(w, (mean0 + mean1)/2)
    y_pred = np.zeros(X_test.shape[0], dtype=int)
    for i in range (X_test.shape[0]):
        if np.dot(w, X_test[i]) > c:
            y_pred[i] = 1
    return y_pred.tolist()
