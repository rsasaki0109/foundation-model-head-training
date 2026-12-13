"""Augmentation, in two places.

* **Image views** (before the backbone, paid once at extraction): view 0 is always the
  clean image; views 1..V-1 are deterministic random crops/flips/colour jitter. Training
  samples one cached view per epoch, recovering most of the benefit of on-the-fly
  augmentation at zero backbone cost per epoch.
* **Feature augmentation** (after the cache, free at train time), in the spirit of
  LOFF-TA (Learning from Offline Foundation Features with Tensor Augmentations):
  Gaussian noise, feature dropout, patch-token dropping, patch-grid flips and mixup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageEnhance

AUG_PRESETS = {
    "none": {},
    "light": {"scale": (0.6, 1.0), "flip": False, "jitter": 0.2},  # robotics: geometry-preserving
    "standard": {"scale": (0.35, 1.0), "flip": True, "jitter": 0.3},
    "strong": {"scale": (0.2, 1.0), "flip": True, "jitter": 0.4},
}


def augment_image(img: Image.Image, preset: str, seed: int) -> Image.Image:
    cfg = AUG_PRESETS[preset]
    if not cfg:
        return img
    rng = np.random.default_rng(seed)
    w, h = img.size
    area = w * h * rng.uniform(*cfg["scale"])
    ratio = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
    cw = int(min(w, round((area * ratio) ** 0.5)))
    ch = int(min(h, round((area / ratio) ** 0.5)))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    if cfg["flip"] and rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    j = cfg["jitter"]
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        img = enh(img).enhance(float(rng.uniform(1 - j, 1 + j)))
    return img


@dataclass
class FeatureAugment:
    """Cheap tensor-space augmentations applied to cached features at train time."""

    noise: float = 0.0  # std of Gaussian noise relative to per-feature std (~0.05-0.2)
    dropout: float = 0.0  # element dropout on vector features
    token_drop: float = 0.0  # fraction of patch tokens dropped (replaced by mean) for patch heads
    hflip: float = 0.0  # probability of flipping the patch grid horizontally
    mixup: float = 0.0  # Beta(alpha, alpha) mixup of features AND targets (classification)

    @property
    def active(self) -> bool:
        return any((self.noise, self.dropout, self.token_drop, self.hflip, self.mixup))

    def __call__(self, feats: dict[str, torch.Tensor], std: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        out = {}
        for name, x in feats.items():
            if not x.is_floating_point():
                out[name] = x
                continue
            is_patch = x.dim() == 3
            if self.noise > 0:
                s = std[name] if std is not None and name in std else x.detach().std(0, keepdim=True)
                x = x + torch.randn_like(x) * s * self.noise
            if self.dropout > 0 and not is_patch:
                x = torch.nn.functional.dropout(x, self.dropout, training=True)
            if is_patch and self.hflip > 0:
                b, p, d = x.shape
                g = int(round(p**0.5))
                if g * g == p:
                    flip = torch.rand(b, device=x.device) < self.hflip
                    if flip.any():
                        xg = x.view(b, g, g, d)
                        x = torch.where(flip[:, None, None, None], xg.flip(2), xg).view(b, p, d)
            if is_patch and self.token_drop > 0:
                keep = (torch.rand(x.shape[:2], device=x.device) > self.token_drop).unsqueeze(-1)
                x = torch.where(keep, x, x.mean(1, keepdim=True))
            out[name] = x
        return out
