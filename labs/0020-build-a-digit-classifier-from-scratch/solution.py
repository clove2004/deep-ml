import math
import random

def train(X_train, y_train, X_val, y_val, n_classes):
    """
    Train a digit classifier using only Python and the math module.

    The dataset contains 8x8 pixel images of digits 0-9, flattened to 64 features.
    Pixel values are normalized to [0, 1].

    Args:
        X_train: list[list[float]] -- training images (each 64 floats)
        y_train: list[int]         -- training labels (each in [0, 10))
        X_val:   list[list[float]] -- validation images
        y_val:   list[int]         -- validation labels
        n_classes: int             -- number of classes (10)

    Returns:
        predict: callable, list[list[float]] -> list[int]
            Takes a list of images, returns a list of predicted class labels.
    """
    # TODO: implement your classifier
    # You may use ANY approach: centroid, KNN, logistic regression,
    # neural net with backprop, decision tree, or anything creative.
    
    def distsquared(a, b):
        return sum((x - y)*(x - y) for x, y in zip(a, b))
    def predict_one(x, X_ref, y_ref, k, n_classes):
        distances = [(distsquared(x, ref_x), label) for ref_x, label in zip(X_ref, y_ref)]
        distances.sort()
        top_k = distances[:k]

        scores = [0.0] * n_classes
        for dist_sq, label in top_k:
            scores[label] += 1.0/(math.sqrt(dist_sq) + 1e-10)
        return scores.index(max(scores))
    k_candidates = [i for i in range (10) if i%2 == 1]
    best_k, best_acc = 1, -float('inf')
    for k in k_candidates:
        y_pred = []
        for x in X_val:
            y_pred.append(predict_one(x, X_train, y_train, k, n_classes))
        correct = sum(1 for m, n in zip(y_pred, y_val) if m == n)
        acc = correct/len(X_val)
        if acc > best_acc:
            best_acc = acc 
            best_k = k 
    X_ref = X_train + X_val
    y_ref = y_train + y_val 

    def predict(X_test):
        y_pred = []
        for x in X_test:
            y_pred.append(predict_one(x, X_ref, y_ref, best_k, n_classes))
        return y_pred
    return predict
