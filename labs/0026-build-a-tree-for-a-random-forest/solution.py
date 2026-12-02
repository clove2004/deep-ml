import numpy as np


class DecisionTree:
    """
    A decision tree classifier that the harness will use as the base learner
    in a Random Forest. The harness will create many DecisionTree instances,
    train each on a different bootstrap sample of the data, and aggregate
    their predictions by majority vote.

    For the ensemble to beat a single tree by a meaningful margin, your trees
    must be DIVERSE. Bootstrap sampling (handled by the harness) gives some
    diversity. The most effective additional source of diversity is to
    randomize WHICH features each split considers -- this is what makes a
    Random Forest different from plain Bagging.

    Use `self.random_state` for any randomness inside your tree so that
    different harness seeds produce different trees.
    """

    def __init__(self, max_depth=10, min_samples_split=2,
                 max_features='sqrt', random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features      # 'sqrt', None, or int
        self.random_state = random_state
        self.tree = None

    def fit(self, X, y):
        """
        Fit the tree on (X, y).

        Args:
            X: numpy array of shape (n_samples, n_features), dtype float
            y: numpy array of shape (n_samples,), integer class labels in [0, n_classes)

        Returns:
            self
        """
        # TODO: build the tree, storing it on self
        n, d = X.shape
        if self.max_features == 'sqrt':
            self.max_features = int(max(1, np.round(np.sqrt(d))))
        elif self.max_features is None:
            self.max_features = d
        else:
            self.max_features = min(int(self.max_features), d)
        rng = np.random.default_rng(self.random_state)

        def should_stop(labels, depth, max_depth, min_samples_split):
            n_labels = len(labels)
            if max_depth is None:
                max_depth = np.inf
            if n_labels < min_samples_split or depth >= max_depth:
                return True 
            unique_val = np.unique(labels)
            if len(unique_val) <= 1:
                return True 
            return False 

        def impurity(labels):
            """Return a non-negative impurity score for a 1D array of integer class labels."""
            # TODO: score how mixed the labels are; 0 for a pure set, larger for more mixed sets.
            if len(labels) == 0:
                return 0.0
            _, counts = np.unique(labels, return_counts = True)
            p = counts / len(labels)
            entropy = - np.sum(p * np.log(p))
            return float(entropy)

        def split_dataset(features, labels, feature_index, threshold):
            mask = features[:, feature_index] <= threshold
            return features[mask], labels[mask], features[~mask], labels[~mask]

        def split_score(parent_labels, left_labels, right_labels):
            # TODO: return a score where higher means the children are purer than the parent.
            n_par, n_left, n_right = len(parent_labels), len(left_labels), len(right_labels)
            if n_par == 0 or n_left == 0 or n_right == 0:
                return 0.0
            score_par = impurity(parent_labels)
            score_left = impurity(left_labels)
            score_right = impurity(right_labels)
            gain = score_par - (n_left/n_par)*score_left - (n_right/n_par)*score_right
            return gain

        def best_split(features, labels, feature_indices):
            # TODO: search feature_indices for the (feature, threshold) that best improves purity.
            feature_index, threshold, score = None, None, 0.0
            for indices in feature_indices:
                cur = np.unique(features[:, indices])
                check_threshold = []
                if len(cur) == 1:
                    check_threshold.append(cur[0])
                n = len(cur)
                for i in range (1, n):
                    check_threshold.append((cur[i] + cur[i - 1])/2)
                for th in check_threshold:
                    _, left_labels, _, right_labels = split_dataset(features, labels, indices, th)
                    cur_score = split_score(labels, left_labels, right_labels)
                    if score < cur_score:
                        score = cur_score
                        feature_index = indices
                        threshold = th 
            return {'feature_index': feature_index, 'threshold': threshold, 'score': score}
        
        def leaf_prediction(labels):
            # TODO: choose a single class label to output for a leaf given the labels that reached it
            labels = np.asarray(labels)
            unique_val, counts = np.unique(labels, return_counts = True)
            return int(unique_val[np.argmax(counts)])

        def build_tree(features, labels, max_depth=10, min_samples_split=2, depth=0):
            if should_stop(labels, depth, max_depth, min_samples_split):
                return {'leaf':True, 'prediction': leaf_prediction(labels)}
            n_features = features.shape[1]
            feature_subset = rng.choice(d, size=self.max_features, replace=False)
            best_splits = best_split(features, labels, feature_subset)
            if best_splits['feature_index'] is None:
                return {'leaf': True, 'prediction': leaf_prediction(labels)}
                
            left_features, left_labels, right_features, right_labels = split_dataset(features, labels, best_splits['feature_index'], best_splits['threshold'])
            return {'leaf': False, 
                    'feature_index': best_splits['feature_index'],
                    'threshold': best_splits['threshold'],
                    'left': build_tree(left_features, left_labels, max_depth, min_samples_split, depth + 1),
                    'right': build_tree(right_features, right_labels, max_depth, min_samples_split, depth + 1)}

        self.tree = build_tree(X, y, self.max_depth, self.min_samples_split, depth=0)

        return self

    def predict(self, X):
        """
        Predict integer class labels for X.

        Args:
            X: numpy array of shape (n_samples, n_features)

        Returns:
            numpy array of shape (n_samples,) with integer class labels
        """
        # TODO: traverse the tree for each row in X
        def predict_example_tree (tree, example):
            if tree['leaf'] == True:
                return tree['prediction']
            if example[tree['feature_index']] <= tree['threshold']:
                return predict_example_tree(tree['left'], example)
            else:
                return predict_example_tree(tree['right'], example)
        n = X.shape[0]
        predictans = np.zeros(n, dtype=int)
        for i in range (n):
            predictans[i] = predict_example_tree(self.tree, X[i])
        return predictans
