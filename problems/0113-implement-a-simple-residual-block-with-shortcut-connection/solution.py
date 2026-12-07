import numpy as np

def residual_block(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    # Your code here
    y1 = w1 @ x
    y1_re = np.maximum(y1, 0)
    y2 = w2 @ y1_re
    y2_re = np.maximum(y2, 0)
    y3 = x + y2_re 
    y3_re = np.maximum(y3, 0)
    return y3_re