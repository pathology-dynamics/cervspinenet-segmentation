import torch
import torch.nn as nn
from segment_anything import sam_model_registry


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class SAMViT_UNet(nn.Module):

    def __init__(self, sam_checkpoint: str, model_type: str = "vit_b"):
        super().__init__()
        sam = sam_model_registry[model_type](checkpoint=None)
        sam.load_state_dict(torch.load(sam_checkpoint, map_location="cpu"))
        self.encoder = sam.image_encoder  # [B, 256, 64, 64] for 1024x1024 input

        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True),
            ResidualBlock(128), SEBlock(128),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True),
            ResidualBlock(64), SEBlock(64),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
            ResidualBlock(32), SEBlock(32),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True),
            ResidualBlock(16), SEBlock(16),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))
