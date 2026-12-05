import numpy as np

def adamw_update(w, g, m, v, t, lr, beta1, beta2, epsilon, weight_decay):
    """
    Perform one AdamW optimizer step.
    Args:
      w: parameter vector (np.ndarray)
      g: gradient vector (np.ndarray)
      m: first moment vector (np.ndarray)
      v: second moment vector (np.ndarray)
      t: integer, current time step
      lr: float, learning rate
      beta1: float, beta1 parameter
      beta2: float, beta2 parameter
      epsilon: float, small constant
      weight_decay: float, weight decay coefficient
    Returns:
      w_new, m_new, v_new
    """
    # Your code here
    m_n = beta1*m + (1 - beta1)*g 
    v_n = beta2*v + (1 - beta2)*(g**2)
    m_c = m_n/(1 - beta1**t)
    v_c = v_n/(1 - beta2**t)
    w_n = w - lr*weight_decay*w - lr * m_c/(np.sqrt(v_c) + epsilon)
    return w_n, m_n, v_n