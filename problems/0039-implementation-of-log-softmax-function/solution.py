import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))