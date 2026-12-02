import numpy as np
def random_forest_feature_importance(trees: list, n_features: int) -> list:
    """
    Calculate feature importance from a random forest using Mean Decrease in Impurity.
    
    Args:
        trees: List of trees, where each tree is a list of node splits.
               Each split is a dict with:
               - 'feature_index': int, the feature used for splitting
               - 'impurity_decrease': float, the weighted impurity decrease
        n_features: Total number of features in the dataset
    
    Returns:
        List of feature importances normalized to sum to 1.0
    """
    lst = [0 for _ in range (n_features)]
    for tree in trees:
        for node_split in tree:
            lst[node_split['feature_index']] += node_split['impurity_decrease']
    lst = np.asarray(lst, dtype=float)
    if np.sum(lst) != 0:
        lst = lst/np.sum(lst)
    return lst.tolist()