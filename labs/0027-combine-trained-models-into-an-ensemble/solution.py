import numpy as np
# You can import any sklearn module you need
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.model_selection import KFold

def train_ensemble(base_models, X_val, y_val):
    """
    Combine K pre-trained base classifiers into an ensemble that predicts class
    labels on new data.

    The harness has already trained the base models on a separate training set.
    You DO NOT retrain them. Instead, use their predictions on (X_val, y_val) to
    figure out how to combine them, then return a `predict` callable that the
    harness will apply to held-out test data.

    Args:
        base_models: list of K trained sklearn-style classifiers. Each has:
            - .predict(X) -> np.ndarray of integer class labels, shape (n,)
            - .predict_proba(X) -> np.ndarray of shape (n, n_classes)
        X_val: numpy array of shape (n_val, n_features) -- standardized
        y_val: numpy array of shape (n_val,) -- integer class labels

    Returns:
        predict: callable taking X (n, n_features) and returning a numpy array
                 of integer class labels, shape (n,)
    """
    # TODO: design a combiner. Some options to consider:
    #   * Hard voting:     majority of base_models[k].predict(X) across k
    #   * Soft voting:     argmax of mean predict_proba across base models
    #   * Weighted voting: weight each model by its validation accuracy
    #   * Stacking:        train a meta-model on base predict_proba outputs
    # The win threshold is set so that naive voting strategies will not pass.
    # Stack each model's probability output side by side into a feature vector.

    val_probs = np.array([m.predict_proba(X_val) for m in base_models])
    # Shape: (K, n_val, n_classes) -> (n_val, K * n_classes)
    val_features = val_probs.transpose(1, 0, 2).reshape(len(y_val), -1)
    models = {
        "SVM": SVC(C=1.0, kernel="rbf", probability=False, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="uniform"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        "Logistic Regression": LogisticRegression(C=0.1, max_iter=2000, random_state=42)
    }
    best_model = models["SVM"]
    best_score = -1.0
    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for name, model in models.items():
        score = 0
        for fold, (train_idx, val_idx) in enumerate(kf.split(val_features)):
            X_train_fold, X_val_fold = val_features[train_idx], val_features[val_idx]
            y_train_fold, y_val_fold = y_val[train_idx], y_val[val_idx]
            model.fit(X_train_fold, y_train_fold)
            score += accuracy_score(y_val_fold, model.predict(X_val_fold))
        if score > best_score:
            best_score = score
            best_model = model

    final_model = clone(best_model)
    final_model.fit(val_features, y_val)

    def predict(X):
        val_probs_X = np.array([m.predict_proba(X) for m in base_models])
        val_features_X = val_probs_X.transpose(1, 0, 2).reshape(X.shape[0], -1)
        return final_model.predict(val_features_X)

    return predict
