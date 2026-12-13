"""open_clip adapter (global embeddings + text tower). ``openclip:ViT-B-32/laion2b_s34b_b79k``."""

from __future__ import annotations

from typing import Any

import torch

from .base import Backbone, BackboneSpec, TokenOutput


class OpenCLIPBackbone(Backbone):
    def __init__(self, model_id: str, name: str | None = None, family: str = "vlm", **_: Any):
        try:
            import open_clip
        except ImportError as e:  # pragma: no cover
            raise ImportError("open_clip backbones need `pip install open_clip_torch`") from e
        arch, _, pretrained = model_id.partition("/")
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained or None)
        model.eval()
        visual = model.visual
        size = visual.image_size[0] if isinstance(visual.image_size, (tuple, list)) else visual.image_size
        mean = getattr(visual, "image_mean", None) or (0.48145466, 0.4578275, 0.40821073)
        std = getattr(visual, "image_std", None) or (0.26862954, 0.26130258, 0.27577711)
        with torch.no_grad():
            dim = model.encode_image(torch.zeros(1, 3, size, size)).shape[-1]
        spec = BackboneSpec(
            name=name or f"openclip:{model_id}",
            source="openclip",
            model_id=model_id,
            embed_dim=int(dim),
            num_layers=1,
            patch_size=size,
            image_size=int(size),
            mean=tuple(mean),
            std=tuple(std),
            family=family,
        )
        super().__init__(spec)
        self.model = model
        self._tok = open_clip.get_tokenizer(arch)

    def forward_tokens(self, pixels: torch.Tensor, layers: list[int]) -> TokenOutput:
        idx = self.normalize_layers(layers)
        emb = self.model.encode_image(pixels)
        tokens = emb[:, None, :]  # a single "patch" so cls/mean/pooled all equal the embedding
        return TokenOutput(hidden=[tokens] * len(idx), layers=idx, grid=(1, 1), pooled=emb)

    @property
    def has_text(self) -> bool:
        return True

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        return self.model.encode_text(self._tok(texts)).float()
