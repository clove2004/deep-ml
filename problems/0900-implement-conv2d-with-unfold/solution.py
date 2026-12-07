import torch
import torch.nn.functional as F

def conv2d_via_unfold(x, W, b, stride=1, padding=0):
    # TODO: implement conv2d using F.unfold + matmul
    N, C_in, h, w = x.shape
    C_out, _, h_k, w_k = W.shape
    h_out = ((h - h_k + 2*padding)//stride) + 1
    w_out = ((w - w_k + 2*padding)//stride) + 1

    # (N, C_in * kH * kW, L) where L = H_out * W_out
    cols = F.unfold(x, kernel_size=(h_k, w_k), padding=padding, stride=stride)

    # (C_out, C_in * kH * kW)
    w_flat = W.reshape(C_out, -1)

    # (N, C_out, L)
    out = torch.matmul(w_flat.unsqueeze(0), cols)

    # (N, C_out, h_out, w_out) + (1, C_out, 1, 1)
    out = out.reshape(N, C_out, h_out, w_out) + b.reshape(1, C_out, 1, 1)
    return out