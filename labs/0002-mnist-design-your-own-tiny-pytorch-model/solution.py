import torch, torch.nn as nn
# input	(N, 1, 28, 28)
# Conv1	(N, 8, 28, 28)
# BN1 + ReLU	(N, 8, 28, 28)
# Pool1	(N, 8, 14, 14)
# Conv2	(N, 12, 14, 14)
# BN2 + ReLU	(N, 12, 14, 14)
# Pool2	(N, 12, 7, 7)
# GAP (2, 2)	(N, 12, 2, 2)
# Flatten	(N, 48)
# FC	(N, 10)
def build_model() -> nn.Module:
    """
    Return a tiny nn.Module for MNIST classification (10 classes).
    IMPORTANT: If total trainable params > 2048, final accuracy will be set to 0.
    Tip: Consider very small convs, global average pooling, and tiny linear head.
    """
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(8)
            self.pool1  = nn.MaxPool2d(2)

            self.conv2 = nn.Conv2d(8, 12, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(12)
            self.pool2 = nn.MaxPool2d(2)

            self.gap = nn.AdaptiveAvgPool2d((2, 2))
            self.fc = nn.Linear(12 * 2 * 2, 10)
            self.act = nn.ReLU()
            
        def forward(self, x):
            x = self.pool1(self.act(self.bn1(self.conv1(x))))
            x = self.pool2(self.act(self.bn2(self.conv2(x))))
            x = self.gap(x)
            x = x.flatten(1)
            return self.fc(x)
    return TinyNet()
