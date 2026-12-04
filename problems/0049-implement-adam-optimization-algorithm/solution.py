import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad
    # variants, which derive gradients from it via autograd. This version uses
    # `grad` only — the objective value `f` is never evaluated.
    # Your code here
    x0 = np.asarray(x0, dtype=float)
    m0 = np.zeros(x0.shape, dtype=float)
    v0 = np.zeros(x0.shape, dtype=float)

    for t in range (1, num_iterations + 1):
        gt = grad(x0)
        mt = beta1*m0 + (1 - beta1)*gt
        vt = beta2*v0 + (1 - beta2)*(gt**2)
        mt_mu = mt/(1 - beta1**t)
        vt_mu = vt/(1 - beta2**t)

        x0, m0, v0 = x0 - learning_rate*(mt_mu/(np.sqrt(vt_mu) + epsilon)), mt, vt
    return x0