import math
import torch

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    # TODO: return a (seq_len, d_model) tensor of sinusoidal positional encodings
    ans = torch.zeros((seq_len, d_model), dtype=torch.float)
    for p in range (seq_len):
        for i in range (d_model):
            if i%2 == 0:
                ans[p][i] = math.sin(p/(10000 ** (i/d_model)))
            else:
                ans[p][i] = math.cos(p/(10000 ** ((i - 1)/d_model)))
    return ans