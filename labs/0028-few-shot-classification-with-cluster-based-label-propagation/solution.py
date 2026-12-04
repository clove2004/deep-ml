import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone

def train(X_unlabeled, X_labeled, y_labeled, X_val, y_val):
    """
    Train a classifier in a semi-supervised setting: you have a tiny labeled
    set (20 samples) and a much larger unlabeled set (1300 samples). A
    classifier trained only on the labeled samples will not generalize well.
    Your task is to use the unlabeled data to do better.

    The Hands-On ML Ch 9 approach: cluster all the data, propagate labels
    the labeled samples to entire clusters, then train a downstream
    classifier on the now-much-larger pseudo-labeled set.

    Args:
        X_unlabeled: numpy array of shape (1300, 64) -- standardized features, no labels
        X_labeled:   numpy array of shape (20, 64)   -- standardized features
        y_labeled:   numpy array of shape (20,)      -- integer labels in [0, 10)
        X_val:       numpy array of shape (200, 64)  -- standardized validation features
        y_val:       numpy array of shape (200,)     -- validation labels

    Returns:
        predict: callable taking X (n, 64) and returning a numpy array of
                 integer class labels in [0, 10), shape (n,)
    """

    # TODO: cluster the data, propagate labels, train a downstream classifier
    K_All = [20, 50, 100]
    best_K, best_model, best_score, best_X_Train, best_y_train = None, None, -np.inf, None, None
    models = {
        "SVM": SVC(C=1.0, kernel="rbf", probability=False, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="uniform"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        "Logistic Regression": LogisticRegression(C=0.1, max_iter=2000, random_state=42)
    }
    X_all = np.vstack([X_labeled, X_unlabeled])
    n_lab = len(X_labeled)
    for K in K_All:
        km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(X_all)

        cluster_labels = {}
        for k in range(K):
            in_cluster = (km.labels_[:n_lab] == k)
            if in_cluster.any():
                cluster_labels[k] = int(np.bincount(y_labeled[in_cluster]).argmax())

        keep = [i for i in range(len(X_all)) if km.labels_[i] in cluster_labels]
        X_pseudo = X_all[keep]
        y_pseudo = np.array([cluster_labels[km.labels_[i]] for i in keep])
        for name, model in models.items():
            clf = clone(model)
            clf.fit(X_pseudo, y_pseudo)
            score = accuracy_score(y_val, clf.predict(X_val))
            if score > best_score:
                best_score = score
                best_model = clf
                best_K = K
                best_X_Train = X_pseudo
                best_y_train = y_pseudo
    final_model = clone(best_model)
    final_model.fit(best_X_Train, best_y_train)

    def predict(X):
        return final_model.predict(X)

    return predict
