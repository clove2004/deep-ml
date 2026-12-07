import torch

def clip_grad_norm(parameters, max_norm: float) -> float:
    # TODO: compute total grad norm, scale in-place if it exceeds max_norm, return original norm
    params = list(parameters)
    L2 = None
    for param in params:
        if param.grad is None:
            continue
        grad_norm = param.grad.detach().norm(2)
        sq_norm = grad_norm*grad_norm
        L2 = sq_norm if L2 is None else L2 + sq_norm
    if L2 is None:
        return 0.0

    L2 = torch.sqrt(L2)
    L2_val = L2.item()
    if L2_val > max_norm and L2_val > 0.0:
        scale = max_norm/L2_val
        with torch.no_grad():
            for param in params:
                if param.grad is not None:
                    param.grad.mul_(scale)
    return L2_val
