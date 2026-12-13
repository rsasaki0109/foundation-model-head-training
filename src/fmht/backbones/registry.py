"""Backbone registry and curated model zoo.

Any backbone can be addressed by a short alias (``dinov2-s``), a prefixed id
(``hf:facebook/dinov2-small``, ``timm:vit_small_patch14_dinov2.lvd142m``,
``openclip:ViT-B-32/laion2b_s34b_b79k``) or a Python factory (``py:my_pkg.models:build``).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .base import Backbone


@dataclass(frozen=True)
class ZooEntry:
    alias: str
    target: str  # prefixed id
    family: str
    params_m: float
    note: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)
    gated: bool = False


ZOO: dict[str, ZooEntry] = {}


def _z(
    alias: str, target: str, family: str, params_m: float, note: str = "", gated: bool = False, **kw: Any
) -> None:
    ZOO[alias] = ZooEntry(alias, target, family, params_m, note, kw, gated)


# --- offline / baseline
_z("toy-vit", "toy:", "random", 0.1, "deterministic random ViT; tests, CI and random-features baseline")
# --- DINO family (self-distillation; strongest general-purpose frozen features)
_z("dinov2-s", "hf:facebook/dinov2-small", "dino", 22, "best CPU default: strong, small, 224px")
_z("dinov2-b", "hf:facebook/dinov2-base", "dino", 86)
_z("dinov2-l", "hf:facebook/dinov2-large", "dino", 304)
_z("dinov2-g", "hf:facebook/dinov2-giant", "dino", 1100, "GPU recommended")
_z(
    "dinov2r-s",
    "hf:facebook/dinov2-with-registers-small",
    "dino",
    22,
    "registers: cleaner patch tokens for dense heads",
)
_z("dinov2r-b", "hf:facebook/dinov2-with-registers-base", "dino", 86)
_z(
    "dinov3-s",
    "hf:facebook/dinov3-vits16-pretrain-lvd1689m",
    "dino",
    21,
    "gated on HF (accept licence)",
    gated=True,
)
_z("dinov3-s+", "hf:facebook/dinov3-vits16plus-pretrain-lvd1689m", "dino", 29, gated=True)
_z("dinov3-b", "hf:facebook/dinov3-vitb16-pretrain-lvd1689m", "dino", 86, gated=True)
_z("dinov3-l", "hf:facebook/dinov3-vitl16-pretrain-lvd1689m", "dino", 300, gated=True)
_z("dinov3-sat-l", "hf:facebook/dinov3-vitl16-pretrain-sat493m", "dino", 300, "satellite imagery", gated=True)
_z(
    "dinov3-convnext-t",
    "hf:facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
    "dino",
    29,
    "CNN distilled from DINOv3: fast on CPU",
    gated=True,
)
# --- JEPA family (predictive; strong patch features, need attentive probes)
_z("ijepa-h", "hf:facebook/ijepa_vith14_1k", "jepa", 630, "use attentive/efficient probe on patch tokens")
_z(
    "vjepa2-l",
    "hf:facebook/vjepa2-vitl-fpc64-256",
    "jepa",
    300,
    "video encoder; image = 2-frame clip",
    num_frames=2,
)
_z("vjepa2-l-16f", "hf:facebook/vjepa2-vitl-fpc64-256", "jepa", 300, "video clips, 16 frames", num_frames=16)
# --- VLM vision towers (language-aligned; enable zero-shot head init)
_z("siglip2-b", "hf:google/siglip2-base-patch16-224", "vlm", 86, "language-aligned; zero-shot init")
_z(
    "siglip2-so400m",
    "hf:google/siglip2-so400m-patch14-384",
    "vlm",
    400,
    "VLM-grade encoder (used by many VLAs)",
)
_z("siglip-b", "hf:google/siglip-base-patch16-224", "vlm", 86)
_z("clip-b16", "hf:openai/clip-vit-base-patch16", "vlm", 86)
_z("clip-b32", "hf:openai/clip-vit-base-patch32", "vlm", 88, "very fast on CPU (49 tokens)")
_z(
    "radio-b",
    "hf:nvidia/C-RADIOv2-B",
    "vlm",
    98,
    "agglomerative (DINO+CLIP+SAM); remote code",
    trust_remote_code=True,
)
# --- efficient CNNs / supervised (edge + robotics latency budgets)
_z("convnext-t", "timm:convnext_tiny.fb_in22k", "supervised", 28)
_z("mnv4-s", "timm:mobilenetv4_conv_small.e2400_r224_in1k", "supervised", 3.8, "~ms latency on CPU; on-robot")
_z(
    "dinov2-s-timm",
    "timm:vit_small_patch14_dinov2.lvd142m",
    "dino",
    22,
    "timm weights of DINOv2-S (518px default)",
)


_CUSTOM: dict[str, Callable[..., Backbone]] = {}


def register_backbone(name: str, factory: Callable[..., Backbone]) -> None:
    """Register a custom backbone factory, then use it everywhere as ``name``."""
    _CUSTOM[name] = factory


def resolve(name: str) -> tuple[str, str, dict[str, Any], str]:
    """Return (source, model_id, kwargs, family) for any accepted backbone name."""
    if name in ZOO:
        e = ZOO[name]
        source, _, model_id = e.target.partition(":")
        return source, model_id, {**e.kwargs, "name": name}, e.family
    if ":" in name:
        source, _, model_id = name.partition(":")
        if source in ("hf", "timm", "openclip", "toy", "py"):
            return source, model_id, {}, ""
    if "/" in name:  # bare HF repo id
        return "hf", name, {}, ""
    raise KeyError(f"unknown backbone {name!r}; see `fmht models` or use hf:/timm:/openclip:/py: prefixes")


def load_backbone(name: str, **kwargs: Any) -> Backbone:
    """Instantiate a frozen backbone in eval mode with gradients disabled."""
    if name in _CUSTOM:
        bb = _CUSTOM[name](**{k: v for k, v in kwargs.items() if v is not None})
    else:
        source, model_id, extra, family = resolve(name)
        kw = {**extra, **{k: v for k, v in kwargs.items() if v is not None}}
        kw.setdefault("family", family)
        if source == "toy":
            from .toy import ToyBackbone

            bb = ToyBackbone(**kw)
        elif source == "hf":
            from .hf import HFBackbone

            bb = HFBackbone(model_id, **kw)
        elif source == "timm":
            from .timm_backbone import TimmBackbone

            bb = TimmBackbone(model_id, **kw)
        elif source == "openclip":
            from .openclip import OpenCLIPBackbone

            bb = OpenCLIPBackbone(model_id, **kw)
        elif source == "py":
            mod, _, fn = model_id.partition(":")
            bb = getattr(importlib.import_module(mod), fn)(**kw)
        else:  # pragma: no cover
            raise KeyError(source)
    bb.eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    return bb


def list_models() -> list[ZooEntry]:
    return list(ZOO.values())
