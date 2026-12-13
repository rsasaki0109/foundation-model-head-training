"""timm adapter: ViTs (incl. DINOv2/EVA/SigLIP weights on the timm hub) and CNNs."""

from __future__ import annotations

from typing import Any

import torch

from .base import Backbone, BackboneSpec, TokenOutput


class TimmBackbone(Backbone):
    def __init__(
        self,
        model_id: str,
        name: str | None = None,
        image_size: int | None = None,
        family: str = "",
        **_: Any,
    ):
        try:
            import timm
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "timm backbones need `pip install 'foundation-model-head-training[timm]'`"
            ) from e
        kwargs: dict[str, Any] = {"pretrained": True, "num_classes": 0}
        if image_size is not None:
            kwargs["img_size"] = image_size
        try:
            model = timm.create_model(model_id, **kwargs)
        except TypeError:
            kwargs.pop("img_size", None)
            model = timm.create_model(model_id, **kwargs)
        model.eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        size = image_size or cfg["input_size"][-1]
        crop_pct = cfg.get("crop_pct", 1.0) or 1.0
        patch = getattr(getattr(model, "patch_embed", None), "patch_size", None)
        patch = patch[0] if isinstance(patch, (tuple, list)) else (patch or 32)
        depth = len(getattr(model, "blocks", [])) or len(getattr(model, "stages", [])) or 1
        spec = BackboneSpec(
            name=name or f"timm:{model_id}",
            source="timm",
            model_id=model_id,
            embed_dim=int(model.num_features),
            num_layers=int(depth),
            patch_size=int(patch),
            image_size=int(size),
            resize_size=int(round(size / crop_pct)) if crop_pct < 1 else None,
            mean=tuple(cfg["mean"]),
            std=tuple(cfg["std"]),
            family=family,
            extra={"vit": hasattr(model, "blocks")},
        )
        super().__init__(spec)
        self.model = model
        if not hasattr(model, "blocks"):
            self.model = self.model.to(memory_format=torch.channels_last)

    def forward_tokens(self, pixels: torch.Tensor, layers: list[int]) -> TokenOutput:
        idx = self.normalize_layers(layers)
        last = self.spec.num_layers - 1
        if not self.spec.extra.get("vit"):
            pixels = pixels.contiguous(memory_format=torch.channels_last)
        if all(i == last for i in idx):
            feats = self.model.forward_features(pixels)
            hidden, grid = self._to_tokens(feats)
            pooled = None
            if hasattr(self.model, "forward_head"):
                pooled = self.model.forward_head(feats, pre_logits=True)
            return TokenOutput(hidden=[hidden] * len(idx), layers=idx, grid=grid, pooled=pooled)
        inter = (
            self.model.forward_intermediates(
                pixels,
                indices=sorted(set(idx)),
                intermediates_only=True,
                output_fmt="NLC",
                return_prefix_tokens=True,
            )
            if self.spec.extra.get("vit")
            else self.model.forward_intermediates(pixels, indices=sorted(set(idx)), intermediates_only=True)
        )
        by_layer = {}
        grid = None
        for i, item in zip(sorted(set(idx)), inter):
            if isinstance(item, tuple):
                spatial, prefix = item
                tokens = torch.cat([prefix, spatial], 1) if prefix is not None else spatial
                n = spatial.shape[1]
                g = int(round(n**0.5))
                grid = (g, g)
            else:
                tokens, grid = self._to_tokens(item)
            by_layer[i] = tokens
        assert grid is not None
        return TokenOutput(hidden=[by_layer[i] for i in idx], layers=idx, grid=grid)

    def _to_tokens(self, feats: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if feats.dim() == 4:  # CNN: NCHW -> NLC
            b, c, h, w = feats.shape
            return feats.flatten(2).transpose(1, 2), (h, w)
        n_prefix = getattr(self.model, "num_prefix_tokens", 1)
        n = feats.shape[1] - n_prefix
        g = int(round(n**0.5))
        return feats, (g, g)
