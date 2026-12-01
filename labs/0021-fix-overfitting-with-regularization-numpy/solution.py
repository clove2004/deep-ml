import numpy as np
def preprocess(X):
        X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
        return np.clip(X, -10.0, 10.0)

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if np.isclose(ss_tot, 0):
        return 1.0 if np.isclose(ss_res, 0) else 0.0
    r2 = 1 - (ss_res / ss_tot)
    return r2
def add_intercept(X):
    ones = np.ones((X.shape[0], 1), dtype=float)
    return np.column_stack((ones, X))
def fit_ridge(X, y, alpha=1.0):
    X_aug = add_intercept(X)
    P = np.eye(X_aug.shape[1], dtype=float)
    P[0, 0] = 0.0
    A = X_aug.T @ X_aug + alpha * P
    b = X_aug.T @ y
    W = np.linalg.solve(A, b)
    return W
def train(X_train, y_train, X_val, y_val):
    """
    Train a regression model that generalizes well despite having
    MORE features than training samples (many are noise or redundant).
    
    WARNING: An unregularized approach WILL overfit here.
    - Unregularized OLS: Train R² ≈ 1.0, Val R² ≈ -5.0
    - You need regularization to pass!
    
    Args:
        X_train: numpy array of shape (n_samples, n_features) -- standardized
                 (~250 samples, ~264 features -- more features than samples!)
        y_train: numpy array of shape (n_samples,) -- target values
        X_val:   numpy array of shape (n_val, n_features) -- standardized
        y_val:   numpy array of shape (n_val,) -- validation targets
    
    Returns:
        predict: callable that takes X (n, n_features) and returns y_pred (n,)
    """
    # TODO: implement a training strategy that avoids overfitting
    # Some ideas:
    #   - Ridge regression (L2): add alpha * ||W||^2 to loss
    #   - Gradient descent with L2 penalty
    #   - Feature selection (remove low-variance or uncorrelated features)
    #   - Early stopping on gradient descent
    #   - Any combination of the above!
    
    X_train = np.asarray(X_train, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    X_train_clip = preprocess(X_train)
    X_val_clip = preprocess(X_val)
    X_val_aug = add_intercept(X_val_clip)
    y_train = np.asarray(y_train, dtype=float).ravel()
    y_val = np.asarray(y_val, dtype=float).ravel()

    alphas = np.logspace(-3, 3, 100)
    best_alpha = alphas[0]
    best_r2 = -np.inf
    for alpha in alphas:
        W = fit_ridge(X_train_clip, y_train, alpha=alpha)
        y_val_pred = X_val_aug @ W
        r2 = r2_score(y_val, y_val_pred)
        if r2 > best_r2:
            best_r2 = r2
            best_alpha = alpha

    X_full = np.concatenate((X_train_clip, X_val_clip), axis=0)
    y_full = np.concatenate((y_train, y_val), axis=0)
    w_final = fit_ridge(X_full, y_full, alpha=best_alpha)

    def predict(X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_clip = preprocess(X)
        X_aug = add_intercept(X_clip)
        return (X_aug @ w_final).ravel()
    return predict