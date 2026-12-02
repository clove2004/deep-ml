import numpy as np

def bagging_classifier(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, n_estimators: int = 10, seed: int = 42) -> np.ndarray:
    """
    Implement a bagging classifier using decision stumps.
    
    Args:
        X_train: Training features of shape (n_samples, n_features)
        y_train: Training labels of shape (n_samples,), binary {0, 1}
        X_test: Test features of shape (n_test_samples, n_features)
        n_estimators: Number of bootstrap samples/base estimators
        seed: Random seed for reproducibility
    
    Returns:
        np.ndarray: Predicted labels for X_test
    """
    n_samples, n_features = X_train.shape
    features_set = [i for i in range (n_features)]
    # Your code here
    def misclassification_error(y_pred, y_true):
        y_pred = np.asarray(y_pred).ravel()
        y_true = np.asarray(y_true).ravel()
        c = np.where(y_pred != y_true, 1, 0)
        return np.mean(c)
    def score_split(bootstrap, feature_index):
        X_c, y_c = X_train[bootstrap], y_train[bootstrap]
        n_c = len(bootstrap)
        best_threshold = -1
        best_direction = -1
        best_score = np.inf 

        thresholds = np.unique(X_c[:, feature_index])
        for threshold in thresholds:
            y_pred_0 = np.where(X_c[:, feature_index] <= threshold, 0, 1)
            y_pred_1 = np.where(X_c[:, feature_index] <= threshold, 1, 0)
            me_0 = misclassification_error(y_pred_0, y_c)
            me_1 = misclassification_error(y_pred_1, y_c)
            if best_score > me_0:
                best_score = me_0
                best_threshold = threshold
                best_direction = 0
            if best_score > me_1:
                best_score = me_1
                best_threshold = threshold
                best_direction = 1
        return best_score, best_threshold, best_direction
    def score_split_all_features(bootstrap):
        X_c, y_c = X_train[bootstrap], y_train[bootstrap]
        n_c = len(bootstrap)

        best_threshold, best_direction, best_score, best_feature_index = -1, -1, np.inf, -1
        for feature_index in features_set:
            score, threshold, direction = score_split(bootstrap, feature_index)
            if best_score > score:
                best_direction = direction
                best_threshold = threshold
                best_score = score
                best_feature_index = feature_index
        return best_feature_index, best_threshold, best_direction
    def predict(example, feature_index, threshold, direction):
        if example[feature_index] <= threshold:
            if direction == 0:
                return 0
            else:
                return 1
        else:
            if direction == 0:
                return 1
            else:
                return 0
    
    def predict_all(X, feature_index, threshold, direction):
        n_x = X.shape[0]
        y_pred_ans = [predict(X[i], feature_index, threshold, direction) for i in range (n_x)]
        return y_pred_ans

    y_pred_bootstraps = []
    rng = np.random.default_rng(seed)
    for _ in range (n_estimators):
        bs = rng.choice(n_samples, size=n_samples, replace=True)
        feature_index, threshold, direction = score_split_all_features(bs)
        y_pred_bootstraps.append(predict_all(X_test, feature_index, threshold, direction))
    y_pred_bootstraps = np.asarray(y_pred_bootstraps)

    y_pred_test = []
    for i in range (X_test.shape[0]):
        cc = y_pred_bootstraps[:, i]
        unique_val, counts = np.unique(cc, return_counts=True)
        y_pred_test.append(unique_val[np.argmax(counts)])
    return np.array(y_pred_test, dtype=int)
