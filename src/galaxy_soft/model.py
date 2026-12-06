import torch
from torch import nn


class SpiralCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Linear(32 * 4 * 4, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images).flatten(start_dim=1)
        return self.classifier(features).squeeze(-1)