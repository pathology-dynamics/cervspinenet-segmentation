# baseline/deeplabv3plus/__init__.py
__all__ = ["dataset", "metrics", "model", "train"]
__version__ = "3.9.2" # Example version - change as needed

from .dataset import SegmentationDataset
from .model import build_model