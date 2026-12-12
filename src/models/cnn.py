import torch
from torch import nn


class SimpleCNN(nn.Module):
    """Osnovni CNN model za CIFAR-10."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            padding=1,
        )
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.classifier = nn.Linear(
            in_features=64 * 8 * 8,
            out_features=10,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.conv1(images)
        features = self.relu(features)
        features = self.pool(features)

        features = self.conv2(features)
        features = self.relu(features)
        features = self.pool(features)

        features = torch.flatten(features, start_dim=1)
        logits = self.classifier(features)
        return logits
