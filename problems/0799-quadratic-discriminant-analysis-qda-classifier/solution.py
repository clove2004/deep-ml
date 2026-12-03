import numpy as np

def qda_predict(X_train, y_train, X_test):
    """
    Train a QDA classifier on (X_train, y_train) and predict labels for X_test.
    Returns a list of predicted class labels (Python ints).
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test)
    n_train, D = X_train.shape
    unique_val, counts = np.unique(y_train, return_counts=True)
    k = len(unique_val)
    means = np.zeros((k, D), dtype=float)
    for i in range(k):
        means[i] = np.mean(X_train[y_train == unique_val[i]], axis=0)
    cov_matrix = np.zeros((k, D, D), dtype=float)
    for i in range(k):
        c = X_train[y_train == unique_val[i]] - means[i]
        cov_matrix[i] = (c.T @ c)/counts[i]
    pik = counts/np.sum(counts)
    # 2. Tính điểm biệt thức delta_k(x) cho từng lớp theo đúng thứ tự unique_val
    n_test = X_test.shape[0]
    scores = np.zeros((n_test, k), dtype=float)

    for i in range(k):
        _, logdet = np.linalg.slogdet(cov_matrix[i])
        inv_cov = np.linalg.inv(cov_matrix[i])
        diff = X_test - means[i]  # Kích thước (n_test, D)

        # Tính (x - mu_k)^T @ Sigma_k^{-1} @ (x - mu_k) cho toàn bộ X_test
        mahalanobis_sq = np.sum((diff @ inv_cov) * diff, axis=1)
        scores[:, i] = -0.5 * logdet - 0.5 * mahalanobis_sq + np.log(pik[i])

    # 3. Chọn lớp có delta_k lớn nhất (argmax tự động ưu tiên lớp đứng trước nếu hòa)
    best_indices = np.argmax(scores, axis=1)
    y_pred = unique_val[best_indices].astype(int).tolist()
    return y_pred
