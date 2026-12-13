"""A tiny, deterministic, dependency-free ViT.

Its weights are random but fixed by seed, so features are reproducible everywhere.
Useful for tests, CI, offline demos and as a *random-features baseline* -- if your
foundation model does not clearly beat ``toy-vit`` the head is learning from pixels,
not from pre-training.
"""

from __future__ import annotations

import torch
from torch import nn

from .base import Backbone, BackboneSpec, TokenOutput


class _ToyViT(nn.Module):
    def __init__(self, dim: int, depth: int, patch: int, image_size: int, seed: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)  # every parameter (incl. default-initialised biases) is seeded
            self._build(dim, depth, patch, image_size, seed)

    def _build(self, dim: int, depth: int, patch: int, image_size: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.patch = nn.Conv2d(3, dim, patch, patch)
        n = (image_size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(dim, 4, dim * 2, dropout=0.0, batch_first=True, norm_first=True)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        with torch.no_grad():
            for p in self.parameters():
                if p.dim() > 1:
                    p.copy_(torch.randn(p.shape, generator=g) * (1.0 / p.shape[-1]) ** 0.5)
                elif p is self.cls or p is self.pos:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            self.pos.copy_(torch.randn(self.pos.shape, generator=g) * 0.02)

    def forward(self, x: torch.Tensor, layers: list[int]) -> list[torch.Tensor]:
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos[:, : x.shape[1] + 1]
        outs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in layers:
                outs.append(self.norm(x) if i == len(self.blocks) - 1 else x)
        return outs


class ToyBackbone(Backbone):
    def __init__(
        self, image_size: int = 64, dim: int = 64, depth: int = 2, patch: int = 8, seed: int = 0, **_
    ):
        spec = BackboneSpec(
            name="toy-vit",
            source="toy",
            model_id=f"toy-vit-d{dim}-l{depth}-p{patch}-s{seed}",
            embed_dim=dim,
            num_layers=depth,
            patch_size=patch,
            image_size=image_size,
            family="random",
        )
        super().__init__(spec)
        self.net = _ToyViT(dim, depth, patch, image_size, seed).eval()

    def forward_tokens(self, pixels: torch.Tensor, layers: list[int]) -> TokenOutput:
        idx = self.normalize_layers(layers)
        order = sorted(set(idx))
        hidden = self.net(pixels, order)
        by_layer = dict(zip(order, hidden))
        g = pixels.shape[-1] // self.spec.patch_size
        return TokenOutput(hidden=[by_layer[i] for i in idx], layers=idx, grid=(g, g))

    def top_blocks(self, start: int) -> list[nn.Module]:
        return list(self.net.blocks[start:])

    def forward_from(self, hidden: torch.Tensor, start: int) -> torch.Tensor:
        h = hidden
        for blk in self.net.blocks[start:]:
            h = blk(h)
        return self.net.norm(h)
