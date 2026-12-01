import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.base import clone
# You may import numpy, pandas, scipy, and sklearn


def train(X_train, y_train, X_val, y_val):
    """
    Design your own tabular binary classifier on real census data.

    X_* are pandas DataFrames with MIXED dtypes (numeric + categorical).
    Features are RAW — you own imputation, encoding, scaling, imbalance
    handling, model choice, and calibration.

    Target: predict whether income is >50K (class 1, minority).

    Args:
        X_train: pd.DataFrame (n_train, n_features)
        y_train: np.ndarray (n_train,) binary labels {0, 1}
        X_val:   pd.DataFrame (n_val, n_features)
        y_val:   np.ndarray (n_val,) binary labels {0, 1}

    Returns:
        predict_proba: callable predict_proba(X) -> np.ndarray (n,)
            Positive-class scores for a DataFrame X with the same
            columns as X_train. Finite scores; ranking is what matters
            for PR-AUC.
    """
    # TODO: build any classical pipeline you like
    # Ideas:
    #   - ColumnTransformer: impute + scale numerics, encode categoricals
    #   - class_weight, resampling / SMOTE on the train fold only
    #   - logistic / SVM / RF / HistGradientBoosting / stacking
    #   - tune on val, refit on train+val
    #   - calibrate on val
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat_pipe = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore", sparse_output=False))

    preprocessor = ColumnTransformer(
        transformers=[ # (name, transformer, columns)
            ("num", num_pipe, num_cols), 
            ("cat", cat_pipe, cat_cols)
        ]
    )
    models = {
        "LogisticRegression": make_pipeline(clone(preprocessor), LogisticRegression(penalty="l2", C=1.0, solver='lbfgs', max_iter=1000, random_state=42)),
        "SVM": make_pipeline(clone(preprocessor), 
                             SVC(
                                C=1.0,
                                kernel="rbf",
                                probability=True,
                                random_state=42)),
        "RandomForest": make_pipeline(clone(preprocessor), 
                                      RandomForestClassifier(
                                        max_depth=14,
                                        min_samples_leaf=5,
                                        max_features="sqrt"
                                    )),
        "HistGradientBoosting": make_pipeline(clone(preprocessor), 
                                          HistGradientBoostingClassifier(
                                            learning_rate=0.05,
                                            max_iter=1000,
                                            max_leaf_nodes=31,
                                            l2_regularization=1.0,
                                            random_state=42
                                        ))
    }
    best_model = models["LogisticRegression"]
    best_pr_auc = -1.0
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_val_pred = model.predict_proba(X_val)[:, 1]
        pr_auc = average_precision_score(y_val, y_val_pred)
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_model = model 

    final_model = clone(best_model)
    final_model.fit(pd.concat([X_train, X_val]), np.concatenate([y_train, y_val]))
    def predict_proba(X):
        return final_model.predict_proba(X)[:, 1]

    return predict_proba
