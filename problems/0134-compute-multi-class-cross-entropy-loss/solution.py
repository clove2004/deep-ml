import numpy as np

def compute_cross_entropy_loss(predicted_probs: np.ndarray, true_labels: np.ndarray, epsilon = 1e-15) -> float:
    # Your code here
    clipped_probs = np.clip(predicted_probs, epsilon, 1 - epsilon)
    L = np.zeros(clipped_probs.shape[0], dtype=float)
    for i in range (clipped_probs.shape[0]):
        L[i] = -true_labels[i] @ np.log(clipped_probs[i])
    return np.mean(L)