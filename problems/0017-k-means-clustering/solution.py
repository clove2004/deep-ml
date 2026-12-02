import numpy as np
def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    # Your code here
    final_centroids = initial_centroids.copy()
    def distsquare(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return np.sum((x-y)**2)
    def new_centroid(lst):
        lst = np.asarray(lst)
        return tuple(np.mean(np.asarray(lst), axis=0).tolist())
    for _ in range (max_iterations):
        dic = dict()
        for i in range (len(points)):
            best_centroid, best_distsquare = None, np.inf
            for j in range (len(final_centroids)):
                d = distsquare(points[i], final_centroids[j])
                if d < best_distsquare:
                    best_centroid = j
                    best_distsquare = d 
            if best_centroid not in dic:
                dic[best_centroid] = []
            dic[best_centroid].append(points[i])
        for key, val in dic.items():
            final_centroids[key] = new_centroid(val)
    return [tuple(np.round(c, 4).tolist()) for c in final_centroids]