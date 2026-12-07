import numpy as np

def overlapping_max_pool2d(x: np.ndarray, kernel_size: int = 3, stride: int = 2) -> np.ndarray:
    """
    Applies overlapping max pooling to a 4D tensor (N, C, H, W).
    Uses ceil mode for output dimensions (allows partial windows at boundaries).

    Args:
        x: Input array of shape (N, C, H, W)
        kernel_size: Size of pooling window (int)
        stride: Stride between pooling windows (int), must be < kernel_size

    Returns:
        A 4D tensor after overlapping pooling with ceil mode.
    """
    # Your code here
    N, C, h_x, w_x = x.shape
    h_out = (h_x - kernel_size + stride - 1) // stride + 1
    w_out = (w_x - kernel_size + stride - 1) // stride + 1
    outputans = np.zeros((N, C, h_out, w_out), dtype=float)
    for i in range (N):
        for j in range (C):
            for k in range (h_out):
                for l in range (w_out):
                    start_h = stride * k
                    start_w = stride * l 
                    end_h = min(start_h + kernel_size, h_x)
                    end_w = min(start_w + kernel_size, w_x)
                    outputans[i][j][k][l] = np.max(x[i, j, start_h : end_h, start_w : end_w])
    return outputans