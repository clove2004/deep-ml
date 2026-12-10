import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class TinyCNN(nn.Module):
    """Small CNN: Conv2d -> ReLU -> pool -> (optional extras) -> Linear."""

    def __init__(self, img_size=8, n_classes=2):
        super().__init__()
        # TODO: define conv, activation, pooling, and classifier layers
        # Input shape: (N, 1, img_size, img_size)
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.pool1  = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(8, 12, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(12)
        self.pool2 = nn.MaxPool2d(2)

        self.gap = nn.AdaptiveAvgPool2d((2, 2))
        self.fc = nn.Linear(12 * 2 * 2, n_classes)
        self.act = nn.ReLU()

    def forward(self, x):
        # TODO: implement forward pass; return logits of shape (N, n_classes)
        x = self.pool1(self.act(self.bn1(self.conv1(x))))
        x = self.pool2(self.act(self.bn2(self.conv2(x))))
        x = self.gap(x)
        x = x.flatten(1)
        return self.fc(x)


def build_model(img_size=8, n_classes=2):
    """Return an instance of your TinyCNN (or equivalent nn.Module)."""
    # TODO: return TinyCNN(img_size=img_size, n_classes=n_classes)
    return TinyCNN(img_size, n_classes)


def train_model(model, train_x, train_y, epochs=15, lr=0.01, batch_size=32, seed=0):
    """Train model on train_x/train_y and return the trained model.

    Args:
        model: nn.Module from build_model
        train_x: FloatTensor (N, 1, H, W)
        train_y: LongTensor (N,)
        epochs: number of full passes over the data
        lr: optimizer learning rate
        batch_size: mini-batch size
        seed: RNG seed for shuffling / init determinism

    Returns:
        Trained model (same instance is fine).
    """
    # TODO:
    # - torch.manual_seed(seed)
    # - CrossEntropyLoss + Adam (or SGD)
    # - mini-batch loop for `epochs` epochs
    # - model.train(); zero_grad -> forward -> loss -> backward -> step
    torch.manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataset = TensorDataset(train_x, train_y)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )
    for _ in range (epochs):
        model.train()
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()

            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    return model
