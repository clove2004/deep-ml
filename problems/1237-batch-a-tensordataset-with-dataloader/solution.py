import torch
from torch.utils.data import TensorDataset, DataLoader

def batch_stats(X, y):
    """Wrap X and y in TensorDataset + DataLoader(batch_size=4, shuffle=False).

    Return (num_batches, first_batch_X_shape_tuple).
    """
    # TODO
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )
    num_batches = len(dataloader)
    first_batch_X, first_batch_y = next(iter(dataloader))
    return num_batches, tuple(first_batch_X.shape)