import torch
import torch.nn as nn
import torchvision.models as models


class HeartRateRegressor(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = models.resnet18(
            weights=None
        )

        self.backbone.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.backbone.fc = nn.Identity()

        self.attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.regressor = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1)
        )

    def forward(self, x):

        batch_size = x.shape[0]
        num_frames = x.shape[1]

        x = x.view(
            batch_size * num_frames,
            1,
            128,
            128
        )

        features = self.backbone(x)

        features = features.view(
            batch_size,
            num_frames,
            512
        )

        weights = self.attention(features)

        weights = torch.softmax(
            weights,
            dim=1
        )

        features = (
            features * weights
        ).sum(dim=1)

        bpm = self.regressor(features)

        return bpm.squeeze(1)