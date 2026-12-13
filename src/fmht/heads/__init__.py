"""Head registry.

``HEADS`` are trained with mini-batch SGD; ``SOLVERS`` are fitted in closed form or
full-batch (and are therefore deterministic and near-instant on CPU).
"""

from __future__ import annotations

from typing import Any

from .sgd import (
    AttentiveProbe,
    DenseHead,
    EfficientProbe,
    FlowPolicyHead,
    Head,
    LayerFusionHead,
    LinearHead,
    MLPHead,
)
from .solvers import KNNHead, fit_knn, fit_lbfgs, fit_ncm, fit_ridge

HEADS: dict[str, type[Head]] = {
    "linear": LinearHead,
    "mlp": MLPHead,
    "attentive": AttentiveProbe,
    "ep": EfficientProbe,
    "dense": DenseHead,
    "layerfuse": LayerFusionHead,
    "flow": FlowPolicyHead,
    "knn": KNNHead,
}

# solver name -> (module class it produces, fit function)
SOLVERS: dict[str, tuple[type[Head], Any]] = {
    "ridge": (LinearHead, fit_ridge),
    "logreg": (LinearHead, fit_lbfgs),
    "ncm": (LinearHead, fit_ncm),
    "knn": (KNNHead, fit_knn),
}

HEAD_INFO = {
    "linear": "linear probe (SGD); the standard benchmark protocol",
    "mlp": "2-layer MLP; small gains over linear at little cost",
    "attentive": "cross-attention probe over patch tokens (needs pool=patch); best for JEPA/MAE features",
    "ep": "efficient projection-free multi-query attentive probe; attentive accuracy at ~linear cost",
    "dense": "per-patch decoder for segmentation / depth (needs pool=patch)",
    "flow": "flow-matching policy head: multimodal action chunks (task=policy / regression)",
    "layerfuse": "learned weighting over multiple layers (extract with layers=[...])",
    "ridge": "closed-form ridge; all lambdas from one eigendecomposition (seconds)",
    "logreg": "full-batch L-BFGS logistic regression with weight-decay path",
    "ncm": "nearest class mean; zero hyper-parameters, instant",
    "knn": "cosine k-NN (DINO protocol); no training",
}


def is_solver(name: str) -> bool:
    return name in SOLVERS


def head_class(name: str) -> type[Head]:
    if name in SOLVERS:
        return SOLVERS[name][0]
    if name not in HEADS:
        raise KeyError(f"unknown head {name!r}; choose from {sorted(set(HEADS) | set(SOLVERS))}")
    return HEADS[name]


__all__ = [
    "HEADS",
    "SOLVERS",
    "HEAD_INFO",
    "Head",
    "LinearHead",
    "MLPHead",
    "AttentiveProbe",
    "EfficientProbe",
    "DenseHead",
    "LayerFusionHead",
    "FlowPolicyHead",
    "KNNHead",
    "head_class",
    "is_solver",
]
