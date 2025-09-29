# baseline/deeplabv3+/model.py
import segmentation_models_pytorch as smp
import torch.nn as nn

def build_model(
    encoder_name: str = "resnet50",
    encoder_weights: str = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """
    DeepLabV3+ from segmentation_models_pytorch
    """
    return smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
