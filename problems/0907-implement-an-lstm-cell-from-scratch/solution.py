import math
import torch
import torch.nn as nn

class LSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        # TODO: create W_ih, W_hh, b_ih, b_hh with the shapes specified above
        self.input_size = input_size
        self.hidden_size = hidden_size

        k = 1.0 / math.sqrt(hidden_size)

        self.W_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.W_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.b_ih = nn.Parameter(torch.empty(4 * hidden_size))
        self.b_hh = nn.Parameter(torch.empty(4 * hidden_size))

        with torch.no_grad():
            self.W_ih.uniform_(-k, k)
            self.W_hh.uniform_(-k, k)
            self.b_ih.uniform_(-k, k)
            self.b_hh.uniform_(-k, k)

    def forward(self, x, state):
        h_prev, c_prev = state
        # TODO: compute the four gates and return (h_new, c_new)

        # (N, 4 * hidden_size)
        g = x @ self.W_ih.T  + self.b_ih + h_prev @ self.W_hh.T + self.b_hh 

        hz = self.hidden_size
        i, f, c_hat, o = torch.sigmoid(g[:, :hz]), torch.sigmoid(g[:, hz: hz*2]), torch.tanh(g[:, hz*2: hz*3]), torch.sigmoid(g[:, hz*3:])
        c_new = f*c_prev + i*c_hat
        h_new = o*torch.tanh(c_new)
        return h_new, c_new