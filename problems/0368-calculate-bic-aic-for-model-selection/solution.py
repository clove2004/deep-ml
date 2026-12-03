import numpy as np

def calculate_aic_bic(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> tuple:
    """
    Calculate AIC and BIC for model selection.
    
    Args:
        y_true: True target values
        y_pred: Predicted values from the model
        k: Number of parameters in the model
    
    Returns:
        Tuple of (AIC, BIC)
    """
    RSS = np.sum((y_pred - y_true)**2)
    n = len(y_pred)
    AIC = n * np.log(RSS/n) + 2*k
    BIC = n * np.log(RSS/n) + k * np.log(n)
    return round(AIC, 4), round(BIC, 4)