import numpy as np

def gradient_boosting_step(X, y, current_predictions, learning_rate=0.1):
    """
    Perform one step of gradient boosting regression using a decision stump.
    
    Args:
        X: Feature matrix (list of lists), shape (n_samples, n_features)
        y: Target values (list), shape (n_samples,)
        current_predictions: Current ensemble predictions (list), shape (n_samples,)
        learning_rate: Learning rate for the update (default 0.1)
    
    Returns:
        List of updated predictions rounded to 4 decimal places
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    current_predictions = np.asarray(current_predictions, dtype=float)
    r = y - current_predictions
    best_mse = np.inf
    best_h = None
    for j in range (X.shape[1]):
        col = X[:, j]
        t = np.unique(col)
        thresholds = []
        for i in range (1, len(t)):
            thresholds.append((t[i] + t[i - 1])/2)
        for threshold in thresholds:
            leftid = np.where(col <= threshold)[0]
            left_val = np.mean(r[leftid])
            rightid = np.where(col > threshold)[0]
            right_val = np.mean(r[rightid])
            h = np.where(col <= threshold, left_val, right_val)
            mse = np.mean((r - h)**2)
            if mse < best_mse:
                best_mse = mse 
                best_h = h 
    if best_h is None:
        best_h = np.full_like(r, np.mean(r))
    return np.round(current_predictions + learning_rate * best_h, 4).tolist()