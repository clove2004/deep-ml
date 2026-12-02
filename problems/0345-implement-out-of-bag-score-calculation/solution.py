import numpy as np

def calculate_oob_score(n_samples: int, bootstrap_indices: list, predictions: list, y_true: list) -> float:
    """
    Calculate the Out-of-Bag score for a bagging ensemble.
    
    Args:
        n_samples: Total number of samples in the dataset
        bootstrap_indices: List of lists containing indices used to train each estimator
        predictions: List of lists containing predictions from each estimator for all samples
        y_true: True labels for all samples
    
    Returns:
        OOB accuracy score as a float
    """
    predictions = np.asarray(predictions)
    dic = dict()
    for i in range (n_samples):
        dic[i] = []
    for model in range (len(bootstrap_indices)):
        oob_indices = [i for i in range (n_samples) if i not in bootstrap_indices[model]]
        for sample in oob_indices:
            dic[sample].append(predictions[model][sample])
    ok, cnt = 0, 0 
    for i in range (n_samples):
        if len(dic[i]) != 0:
            lst = np.asarray(dic[i])
            unique_val, counts = np.unique(lst, return_counts=True)
            pred = unique_val[np.argmax(counts)]
            if pred == y_true[i]:
                ok += 1
            cnt += 1
    if cnt == 0:
        return 0.0
    return np.round(ok/cnt, 4)
       