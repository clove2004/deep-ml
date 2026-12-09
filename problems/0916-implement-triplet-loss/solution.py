import torch
import torch.nn.functional as F

def triplet_loss(anchor, positive, negative, margin=1.0):
    # TODO: mean triplet loss with squared L2 distance
    anchor = torch.as_tensor(anchor, dtype=torch.float32)
    positive = torch.as_tensor(positive)
    negative = torch.as_tensor(negative)
    
    pos_dist_sq = torch.sum((anchor - positive) ** 2, dim=-1)
    neg_dist_sq = torch.sum((anchor - negative) ** 2, dim=-1)
    raw_loss = pos_dist_sq - neg_dist_sq + margin

    loss = torch.clamp(raw_loss, min=0.0)
    return torch.mean(loss)