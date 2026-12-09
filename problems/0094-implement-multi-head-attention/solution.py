import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    return np.dot(X, W_q), np.dot(X, W_k), np.dot(X, W_v)

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Your code here
    d_k = K.shape[1]
    def softmax(s):
        s = np.exp(s - np.max(s, axis=1, keepdims=True))
        return s / np.sum(s, axis=1, keepdims=True)
    return softmax((Q @ K.T)/np.sqrt(d_k)) @ V

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    d_model = Q.shape[1]
    d_k = d_model//n_heads
    ans = None 
    for start in range (0, d_model, d_k):
        end = start + d_k
        attention = self_attention(Q[:, start:end], K[:, start:end], V[:, start:end])
        ans = attention if ans is None else np.concatenate((ans, attention), axis=1)
    return ans