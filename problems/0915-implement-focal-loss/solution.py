import torch
import torch.nn.functional as F

def focal_loss(logits, targets, gamma=2.0):
    # TODO: mean focal loss over the batch
    logits = torch.tensor(logits)
    targets = torch.tensor(targets, dtype=torch.int64)
    log_probs = F.log_softmax(logits, dim=-1)
    n = len(targets)
    log_p_true = torch.zeros(n)
    for i in range (n):
        log_p_true[i] = log_probs[i][targets[i]]
    p_true = torch.exp(log_p_true)
    FL = -((1 - p_true)**(gamma)) * log_p_true
    return torch.mean(FL)
