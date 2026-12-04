import torch
import torch.nn as nn


def single_neuron_forward(x):
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
    # TODO: build nn.Linear(3, 1), set fixed weight/bias under no_grad, return float output
    layer = nn.Linear(3, 1)
    layer.weight.data = torch.tensor([[0.5, -0.2, 0.3]])
    layer.bias.data = torch.tensor([0.1])
    y = layer(x)
    return y.item()
