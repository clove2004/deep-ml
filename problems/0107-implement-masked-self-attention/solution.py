import numpy as np

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return np.dot(X, W_q), np.dot(X, W_k), np.dot(X, W_v)

def masked_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Compute masked self-attention.
    """
    # Your code here
    d_k = K.shape[1]
    scores = (Q @ K.T) / np.sqrt(d_k) + mask
    row_max = np.max(scores, axis=1, keepdims=True)
    safe_max = np.where(np.isneginf(row_max), 0.0, row_max)
    exp_scores = np.exp(scores - safe_max)

    row_sum = np.sum(exp_scores, axis=1, keepdims=True)
    attention_weights = np.where(row_sum == 0.0, 0.0, exp_scores / np.where(row_sum == 0.0, 1.0, row_sum))
    return attention_weights @ V