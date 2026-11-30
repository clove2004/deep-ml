import numpy as np

def precision_recall_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute precision-recall pairs for different probability thresholds.
    
    Args:
        y_true: List of true binary labels (0 or 1)
        y_scores: List of predicted probabilities or confidence scores
    
    Returns:
        Tuple of (precisions, recalls, thresholds) where each is a list
    """
    # Your code here
    thresholds = np.unique(y_scores)[::-1]
    precisions, recalls = [], []
    for t in thresholds:
        y_pred = [1 if i >= t else 0 for i in y_scores]
        TP, FP, FN = 0, 0, 0
        for i in range (len(y_scores)):
            if y_pred[i] == y_true[i] and y_pred[i] == 1:
                TP += 1
            elif y_pred[i] != y_true[i]:
                if y_pred[i] == 1:
                    FP += 1
                else:
                    FN += 1
        if TP + FP == 0:
            precisions.append(1.0)
        else:
            precisions.append(TP/(TP + FP))
        if TP + FN == 0:
            recalls.append(0.0)
        else:
            recalls.append(TP/(TP + FN))
    return precisions, recalls, thresholds

