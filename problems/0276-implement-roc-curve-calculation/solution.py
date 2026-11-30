import numpy as np

def compute_roc_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute ROC curve points (FPR, TPR) for binary classification.
    
    Args:
        y_true: Binary ground truth labels (0 or 1)
        y_scores: Predicted scores/probabilities for the positive class
    
    Returns:
        Tuple of (fpr, tpr) where each is a list of floats
    """
    # Your code here
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores, dtype=float)
    if len(y_scores) == 0:
        return [], []
    thresholds = np.unique(y_scores)[::-1]
    thresholds = np.concatenate(([thresholds[0] + 1.0], thresholds))

    FPR, TPR = [], []
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)

    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))

        fpr = float(FP / n_neg) if n_neg > 0 else 0.0
        tpr = float(TP / n_pos) if n_pos > 0 else 0.0
        FPR.append(fpr)
        TPR.append(tpr)

    return FPR, TPR