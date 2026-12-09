import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        # TODO: store d_head, create q/k/v/out projections (all bias=False)
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        # x: (B, T, d_model); mask: (T, T) of 0 and -inf, or None
        # TODO: project, reshape into heads, scaled dot-product, mask, softmax, combine, reshape back, out_proj
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        B, T, _ = x.shape

        q = q.view(B, T, self.num_heads, self.d_head).transpose(1, 2) # (B, num_heads, T, d_head)
        k = k.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5) # (B, num_heads, T, T)

        if mask is not None:
            scores = scores + mask
        attn_weights = F.softmax(scores, dim=-1)

        out = attn_weights @ v # (B, num_heads, T, d_head)
        out = out.transpose(1, 2).reshape(B, T, -1) # (B, T, d_model)

        return self.out_proj(out)