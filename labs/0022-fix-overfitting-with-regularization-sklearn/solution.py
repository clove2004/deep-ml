import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV, ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import r2_score
from sklearn.base import clone
# You can import any sklearn module you need

def _clip_outliers(X):
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.clip(X, -10.0, 10.0)

def train(X_train, y_train, X_val, y_val):
    """
    Train a regression model that generalizes well despite having
    MORE features than training samples (many are noise or redundant).
    
    WARNING: LinearRegression() WILL overfit here.
    - LinearRegression(): Train R² ≈ 1.0, Val R² ≈ -5.0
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
    # TODO: fit a regularized model and return a predict function
    # 
    # Ideas:
    #   - Ridge(alpha=??) or RidgeCV (auto-tunes alpha)
    #   - Lasso(alpha=??) or LassoCV (auto-tunes + feature selection)
    #   - ElasticNet (combines L1 + L2)
    #   - SelectKBest + Ridge pipeline
    #   - Any sklearn approach that handles overfitting!
    #
    # Plain LinearRegression() will NOT work here.
    X_train = np.asarray(X_train, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    y_val = np.asarray(y_val, dtype=float).ravel()
    clipper = FunctionTransformer(_clip_outliers)

    ridge_alphas = np.logspace(0, 4, 30)
    l1_alphas = np.logspace(-3, 0.3, 30)
    models = {
        # "Ridge": make_pipeline(clipper, Ridge(alpha=1.0, max_iter=10000)),
        # "Lasso": make_pipeline(clipper, Lasso(alpha=0.1, max_iter=10000)),
        # "Elastic": make_pipeline(clipper, ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)),
        "Ridge_CV": make_pipeline(clipper, RidgeCV(alphas=ridge_alphas, cv=5)),
        "Lasso_CV": make_pipeline(clipper, LassoCV(alphas=l1_alphas, cv=5, random_state=42, max_iter=5000)),
        "Elastic_CV": make_pipeline(clipper, ElasticNetCV(alphas=l1_alphas, cv=5, random_state=42, max_iter=5000, l1_ratio=[0.2, 0.5, 0.8, 0.95]))
    }
    best_model = models["Ridge_CV"]
    best_R2 = -1e10
    for name, model in models.items():
        model.fit(X_train, y_train)
        R2cur = r2_score(y_val, model.predict(X_val))
        if best_R2 < R2cur:
            best_R2 = R2cur
            best_model = model
    final_model = clone(best_model)
    final_model.fit(np.concatenate((X_train, X_val), axis=0), np.concatenate((y_train, y_val), axis=0))

    def predict(X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return final_model.predict(X).ravel()
    return predict
    pass
