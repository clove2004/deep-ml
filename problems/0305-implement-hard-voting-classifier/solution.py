import numpy as np
def hard_voting_classifier(predictions: list[list[int]]) -> list[int]:
    """
    Implement a hard voting classifier using majority vote.
    
    Args:
        predictions: 2D list where predictions[i][j] is classifier i's prediction for sample j
        
    Returns:
        List of final predictions using majority vote
    """
    predictions = np.asarray(predictions)
    n_classes, n_samples = predictions.shape
    ans = []
    for j in range (n_samples):
        c = predictions[:, j]
        unique_val, counts = np.unique(c, return_counts=True)
        mx = np.max(counts)
        i = np.inf
        for k in range (len(counts)):
            if counts[k] == mx and unique_val[k] < i:
                i = unique_val[k]
        ans.append(i)
    return ans
