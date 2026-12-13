"""Backbone abstraction.

A backbone adapter only has to do two things:

1. ``preprocess``: turn a list of PIL images (or video clips) into a pixel tensor, and
2. ``forward_tokens``: return the token sequence of the requested layers.

Everything else (CLS / mean / patch-grid pooling, multi-layer naming, dtype handling,
caching) is shared, so adding a new foundation model is typically ~30 lines.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class BackboneSpec:
    """Everything that determines the *values* of extracted features (and hence the cache key)."""

    name: str
    source: str  # hf | timm | openclip | toy | custom
    model_id: str
    revision: str | None = None
    embed_dim: int = 0
    num_layers: int = 0
    patch_size: int = 16
    image_size: int = 224
    resize_size: int | None = None  # shorter side before center crop (None -> image_size)
    mean: tuple[float, ...] = IMAGENET_MEAN
    std: tuple[float, ...] = IMAGENET_STD
    modality: str = "image"  # image | video
    num_frames: int = 1
    family: str = ""  # dino | jepa | vlm | supervised | robotics | random
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mean"] = list(self.mean)
        d["std"] = list(self.std)
        return d


@dataclass
class TokenOutput:
    hidden: list[torch.Tensor]  # one (B, T, D) tensor per requested layer
    layers: list[int]  # normalised (non-negative) layer indices, aligned with ``hidden``
    grid: tuple[int, ...]  # (gh, gw) or (gt, gh, gw) for video
    pooled: torch.Tensor | None = None  # model-specific global embedding (e.g. SigLIP MAP / CLIP proj)

    @property
    def num_patches(self) -> int:
        return int(np.prod(self.grid))


def _to_rgb(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB") if img.mode != "RGB" else img
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr[..., :3])


def resize_center_crop(img: Image.Image, resize: int, crop: int) -> Image.Image:
    w, h = img.size
    scale = resize / min(w, h)
    nw, nh = max(crop, round(w * scale)), max(crop, round(h * scale))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - crop) // 2, (nh - crop) // 2
    return img.crop((left, top, left + crop, top + crop))


class Preprocessor:
    """Picklable image -> tensor transform determined entirely by a :class:`BackboneSpec`.

    Kept separate from the model so DataLoader workers do not need the backbone weights.
    """

    def __init__(self, spec: BackboneSpec):
        self.spec = spec
        self.mean = torch.tensor(spec.mean).view(3, 1, 1)
        self.std = torch.tensor(spec.std).view(3, 1, 1)

    def image(self, img: Any) -> torch.Tensor:
        s = self.spec
        img = resize_center_crop(_to_rgb(img), s.resize_size or s.image_size, s.image_size)
        x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255.0)
        return (x - self.mean) / self.std

    def one(self, item: Any) -> torch.Tensor:
        """Image -> (3,H,W); video clip (list of frames) -> (T,3,H,W)."""
        if self.spec.modality == "video":
            frames = item if isinstance(item, (list, tuple)) else [item]
            t = self.spec.num_frames
            idx = np.linspace(0, len(frames) - 1, t).round().astype(int) if len(frames) > 1 else [0] * t
            return torch.stack([self.image(frames[i]) for i in idx])
        return self.image(item)

    def __call__(self, items: list[Any]) -> torch.Tensor:
        return torch.stack([self.one(it) for it in items])


class Backbone(torch.nn.Module):
    """Frozen feature extractor. Subclasses implement :meth:`forward_tokens`."""

    spec: BackboneSpec

    def __init__(self, spec: BackboneSpec):
        super().__init__()
        self.spec = spec

    @property
    def preprocessor(self) -> Preprocessor:
        return Preprocessor(self.spec)

    def preprocess(self, items: list[Any]) -> torch.Tensor:
        """Images -> (B,3,H,W); video clips (lists of frames) -> (B,T,3,H,W)."""
        return self.preprocessor(items)

    # ------------------------------------------------------------------ model
    def normalize_layers(self, layers: list[int]) -> list[int]:
        n = self.spec.num_layers
        out = []
        for layer in layers:
            idx = layer + n if layer < 0 else layer
            if not 0 <= idx < n:
                raise ValueError(f"layer {layer} out of range for {self.spec.name} ({n} layers)")
            out.append(idx)
        return out

    def forward_tokens(self, pixels: torch.Tensor, layers: list[int]) -> TokenOutput:  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------------ partial fine-tuning
    def top_blocks(self, start: int) -> list[torch.nn.Module]:
        """Transformer blocks ``start..L-1`` (for LoRA on the top of a frozen model)."""
        raise NotImplementedError(f"{type(self).__name__} does not support partial fine-tuning")

    def forward_from(self, hidden: torch.Tensor, start: int) -> torch.Tensor:
        """Run blocks ``start..L-1`` (+ final norm) on cached layer ``start-1`` tokens (B, T, D)."""
        raise NotImplementedError(f"{type(self).__name__} does not support partial fine-tuning")

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        raise NotImplementedError(f"{self.spec.name} has no text tower (needed for zero-shot head init)")

    @property
    def has_text(self) -> bool:
        return False


# ---------------------------------------------------------------------- pooling


def field_name(kind: str, layer: int, last_layer: int) -> str:
    return kind if layer == last_layer else f"{kind}@{layer}"


def _pool_grid(patches: torch.Tensor, grid: tuple[int, ...], target: int | None) -> torch.Tensor:
    """(B,P,D) patch tokens -> (B,g*g,D) after averaging time and adaptive-pooling space."""
    b, _, d = patches.shape
    if len(grid) == 3:
        patches = patches.view(b, *grid, d).mean(1)
        gh, gw = grid[1], grid[2]
    else:
        gh, gw = grid
        patches = patches.view(b, gh, gw, d)
    if target is None or (gh <= target and gw <= target):
        return patches.reshape(b, gh * gw, d)
    x = patches.permute(0, 3, 1, 2)
    if gh % target == 0 and gw % target == 0:  # same result, but static kernel (ONNX-exportable)
        x = F.avg_pool2d(x, (gh // target, gw // target))
    else:
        x = F.adaptive_avg_pool2d(x, (target, target))
    return x.flatten(2).transpose(1, 2).contiguous()


def pool_tokens(
    out: TokenOutput,
    pool: list[str],
    last_layer: int,
    patch_grid: int | None = None,
) -> dict[str, torch.Tensor]:
    """Turn raw token sequences into named fixed-shape feature fields.

    pool kinds: ``cls`` (first prefix token, falls back to mean for models without CLS),
    ``mean`` (mean of patch tokens), ``pooled`` (model's own global embedding),
    ``patch`` (patch tokens on a ``patch_grid`` x ``patch_grid`` grid), ``max`` (max over patches),
    ``tokens`` (the raw full sequence, cached for partial fine-tuning of the top blocks).
    """
    fields: dict[str, torch.Tensor] = {}
    p = out.num_patches
    for layer, h in zip(out.layers, out.hidden):
        prefix = h.shape[1] - p
        if prefix < 0:
            raise RuntimeError(f"token count {h.shape[1]} smaller than grid {out.grid}")
        patches = h[:, prefix:]
        for kind in pool:
            if kind == "pooled":
                continue
            name = field_name(kind, layer, last_layer)
            if kind == "cls":
                fields[name] = h[:, 0] if prefix > 0 else patches.mean(1)
            elif kind == "mean":
                fields[name] = patches.mean(1)
            elif kind == "max":
                fields[name] = patches.amax(1)
            elif kind == "patch":
                fields[name] = _pool_grid(patches, out.grid, patch_grid)
            elif kind == "tokens":  # the full sequence (prefix + patches): input of `forward_from`
                fields[name] = h
            else:
                raise ValueError(f"unknown pool kind {kind!r}")
    if "pooled" in pool:
        if out.pooled is not None:
            fields["pooled"] = out.pooled
        else:  # graceful fallback so recipes stay portable across backbones
            h = out.hidden[-1]
            prefix = h.shape[1] - p
            fields["pooled"] = h[:, 0] if prefix > 0 else h[:, prefix:].mean(1)
    return fields


def grid_for(image_size: int, patch_size: int) -> tuple[int, int]:
    g = image_size // patch_size
    return (g, g)


def infer_grid(num_tokens: int, image_hw: tuple[int, int], patch_size: int) -> tuple[int, int]:
    gh, gw = image_hw[0] // patch_size, image_hw[1] // patch_size
    if gh * gw <= num_tokens:
        return gh, gw
    g = int(math.isqrt(num_tokens))
    return g, g
