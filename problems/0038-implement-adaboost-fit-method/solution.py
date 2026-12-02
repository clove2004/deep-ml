import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []
    def score(xj, threshold):
        c = np.where(xj >= threshold, 1, -1)
        c = np.where(c != y, 1, 0)
        return np.sum(c*w)
    # Your code here
    def h(feature, threshold, polarity):
        return polarity * np.where(X[:, feature] >=threshold, 1, -1)
    for _ in range (n_clf):
        best_feature, best_threshold, best_e, best_polarity = -1, -1, np.inf, -1
        for j in range (n_features):
            xj = X[:, j]
            thresholds = np.unique(xj)
            for threshold in thresholds:
                e = score(xj, threshold)
                polarity = 1
                if e > 0.5:
                    e, polarity = 1.0 - e, -1
                if e < best_e:
                    best_feature = j
                    best_threshold = threshold
                    best_e = e 
                    best_polarity = polarity
        alpha = (1/2)*np.log((1-best_e)/(best_e + 10**(-10)))
        hx = h(best_feature, best_threshold, best_polarity)
        w = w * np.exp(-alpha * y * hx)
        w = w / np.sum(w)
        clfs.append({'polarity': best_polarity, 'threshold': best_threshold, 'feature_index': best_feature, 'alpha': alpha})
    return clfs
    