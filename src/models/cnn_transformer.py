import torch
from torch import nn

from src.models.cnn import SimpleCNN


class CNNTransformer(nn.Module):
    """CNN feature extractor followed by a Transformer encoder for CIFAR-10."""

    def __init__(self) -> None:
        super().__init__()
        self.features = SimpleCNN().features
        self.position_embedding = nn.Parameter(torch.randn(1, 16, 128) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.classifier = nn.Linear(in_features=128, out_features=10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        tokens = features.flatten(start_dim=2).transpose(1, 2)
        tokens = tokens + self.position_embedding
        encoded = self.transformer(tokens)
        pooled = encoded.mean(dim=1)
        return self.classifier(pooled)
