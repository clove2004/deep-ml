import torch
import torch.nn as nn
# class ResidualBlock(nn.Module):
#     def __init__(self, dim):
#         super().__init__()
#         self.block = nn.Sequential(
#             nn.Linear(dim, dim),
#             nn.BatchNorm1d(dim),
#             nn.GELU(),
#             nn.Linear(dim, dim),
#             nn.BatchNorm1d(dim),
#         )
#         self.shortcut = nn.Identity()
#         self.gelu = nn.GELU()
#     def forward(self, x):
#         return self.gelu(self.block(x) + self.shortcut(x))
        
# class DeepNetwork(nn.Module):
#     def __init__(self, input_size=784, hidden_size=128, num_classes=10):
#         super().__init__()
        
#         # Input projection
#         self.input_layer = nn.Linear(input_size, hidden_size)
        
#         # 30 hidden layers (15 blocks * 2 linear layers)
#         self.blocks = nn.Sequential(
#             *[ResidualBlock(hidden_size) for _ in range(15)]
#         )
        
#         # Output layer
#         self.output_layer = nn.Linear(hidden_size, num_classes)
        
#         # Activation
#         self.activation = nn.GELU()
    
#     def forward(self, x):
#         # Flatten input
#         x = x.view(x.size(0), -1)
        
#         # Input projection
#         x = self.activation(self.input_layer(x))

#         # Residual blocks
#         x = self.blocks(x)

#         # Output logits
#         x = self.output_layer(x)

#         return x
class DeepNetwork(nn.Module):
    '''
    A very deep network that trains poorly!
    
    This 30-layer network achieves only ~20% accuracy due to:
    - Vanishing gradients
    - No skip connections
    - No normalization
    - Poor gradient flow
    
    Your task: Fix this network to achieve 90%+ accuracy while keeping ≥30 layers!
    
    You can:
    - Add skip/residual connections (ResNet style)
    - Add dense connections (DenseNet style)
    - Add batch normalization or layer normalization
    - Change activation functions
    - Reorganize the architecture
    - Add any architectural improvements you know
    
    You CANNOT:
    - Reduce the number of layers below 30
    '''
    
    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super().__init__()
        
        # Input projection
        self.input_layer = nn.Linear(input_size, hidden_size)
        
        # 30 hidden layers (this is the deep part that needs fixing!)
        self.layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size)
            for _ in range(30)
        ])

        self.norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_size)
            for _ in range(30)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, num_classes)
        
        # Activation
        self.activation = nn.GELU()
    
    def forward(self, x):
        x = x.view(x.size(0), -1)

        x = self.activation(self.input_layer(x))

        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            residual = x

            x = layer(x)
            x = norm(x)

            # Residual connection
            x = self.activation(x + residual)

        x = self.output_layer(x)
        return x
