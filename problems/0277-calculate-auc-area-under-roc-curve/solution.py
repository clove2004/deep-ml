import numpy as np

def calculate_auc(y_true, y_scores):
    """
    Calculate the Area Under the ROC Curve (AUC).
    
    Args:
        y_true: List or array of binary ground truth labels (0 or 1)
        y_scores: List or array of predicted probabilities or confidence scores
        
    Returns:
        AUC value as a float
    """
    # Your code here
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores, dtype=float)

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
    n = len(FPR)
    ans = 0
    for i in range (1, n):
        ans += (1/2)*(TPR[i] + TPR[i - 1])*(FPR[i] - FPR[i - 1])
    return ans