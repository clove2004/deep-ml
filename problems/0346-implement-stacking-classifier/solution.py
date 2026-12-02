import numpy as np

def stacking_classifier(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                        base_classifiers: list, meta_classifier, n_folds: int = 5) -> np.ndarray:
    """
    Implement a stacking classifier ensemble.
    
    Args:
        X_train: Training features of shape (n_samples, n_features)
        y_train: Training labels of shape (n_samples,)
        X_test: Test features of shape (m_samples, n_features)
        base_classifiers: List of classifier functions
        meta_classifier: Meta-level classifier function
        n_folds: Number of cross-validation folds
    
    Returns:
        np.ndarray: Final predictions on X_test
    """
    # Your code here
    n_samples, n_test, n_base = X_train.shape[0], X_test.shape[0], len(base_classifiers)

    meta_train = np.zeros((n_samples, n_base), dtype=y_train.dtype)
    meta_test = np.zeros((n_test, n_base), dtype=y_train.dtype)

    fold_size = n_samples//n_folds
    for fold in range (n_folds):
        start = fold * fold_size
        end = n_samples if fold == n_folds - 1 else (fold + 1)*fold_size

        val_idx = np.arange(start, end)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[val_idx] = False

        X_tr, y_tr = X_train[train_mask], y_train[train_mask]
        X_val = X_train[val_idx]

        for j, clf in enumerate(base_classifiers):
            meta_train[val_idx, j] = np.asarray(clf(X_tr, y_tr, X_val)).ravel()
    
    for j, clf in enumerate(base_classifiers):
        meta_test[:, j] = np.asarray(clf(X_train, y_train, X_test)).ravel()
    
    final_predictions = meta_classifier(meta_train, y_train, meta_test)

    return np.asarray(final_predictions, dtype=int).ravel()