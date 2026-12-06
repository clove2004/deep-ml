import numpy as np

def optimizer_step(param, grad, state, lr):
    '''
    Update a parameter using its gradient.
    
    Args:
        param: numpy array - current parameter values (any shape)
        grad: numpy array - gradient of loss w.r.t. param (same shape)
        state: dict - persists between calls, use to store any needed values
                      Example: state = {'step': 5, 'momentum': np.array([...])}
                      First call: state = {} (empty dict)
        lr: float - learning rate
    
    Returns:
        new_param: numpy array - updated parameter (must be same shape as param)
        state: dict - updated state dictionary
    '''
    # TODO: Implement your optimizer update rule
    # Hint: Think about gradient descent and how to use the gradient to update the parameter
    beta1, beta2, eps = 0.9, 0.999, 10**(-8)
    param = np.asarray(param, dtype=float)
    m, v = np.zeros_like(param, dtype=float), np.zeros_like(param, dtype=float)
    step = 1
    if state:
        m = state['m']
        v = state['v']
        step = state['step']
    m_n = beta1*m + (1 - beta1)*grad
    v_n = beta2*v + (1 - beta2)*(grad**2)

    m_c = m_n / (1 - beta1**step)
    v_c = v_n / (1 - beta2**step)

    new_param = param - lr * (m_c/(np.sqrt(v_c) + eps))
    state['step'] = step + 1
    state['m'] = m_n
    state['v'] = v_n
    return new_param, state
