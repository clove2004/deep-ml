import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    loss = torch.zeros(len(targets), dtype=logits.dtype, device=logits.device)
    logits = logits - logits.amax(dim=-1, keepdim=True)
    n = len(targets)
    for i in range (n):
        loss[i] = - (logits[i][targets[i]] - torch.log(torch.sum(torch.exp(logits[i]))))
    return torch.mean(loss)