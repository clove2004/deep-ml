import numpy as np

def loss_function(preds: np.ndarray, target: np.ndarray, reduction: str = "mean", **kwargs):
    """
    preds:     [N, C] softmax probabilities (rows sum to 1)
    target:    [N]    class indices (int64)
    reduction: how to aggregate per-sample losses:
               "mean" → average over batch (gradient scaled by 1/N)
               "sum"  → sum over batch (gradient unscaled)
               "none" → return per-sample loss vector (no aggregation)
    **kwargs:  absorbs any extra arguments from the training harness

    Returns: (loss, grad) where grad has the same shape as preds
    """
    # Your implementation here
    assert preds.ndim == 2
    N, C = preds.shape
    assert target.shape == (N,)
    assert np.issubdtype(target.dtype, np.integer)
    assert np.all(target >= 0) and np.all(target < C)

    eps = 1e-12
    rows = np.arange(N)
    p_true = np.clip(preds[rows, target], eps, 1.0)

    loss = -np.log(p_true)
    lossans = None
    
    grad = np.zeros_like(preds)
    grad[rows, target] = -1.0 / p_true
    if reduction == "mean":
        lossans = float(np.mean(loss))
        scale = 1.0/N
    elif reduction == "sum":
        lossans = float(np.sum(loss))
        scale = 1.0
    elif reduction == "none":
        lossans = loss
        scale = 1.0
    else:
        raise ValueError()
    grad = grad * scale
    return lossans, grad