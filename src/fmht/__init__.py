"""foundation-model-head-training (fmht).

Freeze a foundation model, extract features once, train heads many times -- on a CPU.

>>> import fmht
>>> train = fmht.extract("dinov2-s", "folder:data/pets", split="train")
>>> val = fmht.extract("dinov2-s", "folder:data/pets", split="val")
>>> result = fmht.train(train, val, head="logreg", out_dir="runs/pets")
>>> pred = fmht.Predictor.load("runs/pets")
>>> pred.predict(["cat.jpg"])["label"]
"""

__version__ = "0.1.0"

from .backbones import list_models, load_backbone, register_backbone
from .data import FeatureAugment, open_source
from .extract import ExtractConfig, extract, extract_splits
from .inspection import Inspector
from .predict import Predictor
from .store import FeatureStore
from .train import TrainConfig, TrainResult, evaluate_head, load_head, train

__all__ = [
    "__version__",
    "ExtractConfig",
    "FeatureAugment",
    "FeatureStore",
    "Inspector",
    "Predictor",
    "TrainConfig",
    "TrainResult",
    "evaluate_head",
    "extract",
    "extract_splits",
    "list_models",
    "load_backbone",
    "load_head",
    "open_source",
    "register_backbone",
    "train",
]
