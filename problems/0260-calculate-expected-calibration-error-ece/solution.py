import numpy as np

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    Calculate the Expected Calibration Error (ECE).
    
    Args:
        y_true: List or array of true binary labels (0 or 1)
        y_prob: List or array of predicted probabilities for the positive class
        n_bins: Number of bins for grouping predictions (default: 10)
    
    Returns:
        float: ECE value rounded to 3 decimal places
    """
    # Your code here
    ECE = 0
    y_prob = np.asarray(y_prob)
    y_true = np.asarray(y_true)
    for i in range (1, n_bins + 1):
        st, en = (i - 1)/n_bins, i/n_bins
        if i == 1:
            idx = np.where((y_prob >= st)&(y_prob <= en))[0]
        else:
            idx = np.where((y_prob > st)&(y_prob <= en))[0]
        if len(idx) == 0:
            continue
        conf = np.mean(y_prob[idx])
        acc = np.mean(y_true[idx])
        ECE += len(idx) * np.abs(conf - acc)
    ECE /= len(y_prob)
    return round(ECE, 3)