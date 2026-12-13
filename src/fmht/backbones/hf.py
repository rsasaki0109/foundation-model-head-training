"""Hugging Face ``transformers`` adapter.

One generic adapter covers DINOv2 / DINOv2-with-registers / DINOv3, I-JEPA, V-JEPA 2,
CLIP, SigLIP / SigLIP 2, plain ViTs, and remote-code models such as C-RADIO.
The number of prefix tokens (CLS + registers) is inferred from the token count, so new
checkpoints usually work without code changes.
"""

from __future__ import annotations

from typing import Any

import torch

from .base import IMAGENET_MEAN, IMAGENET_STD, Backbone, BackboneSpec, TokenOutput


def _require_transformers():
    try:
        import transformers  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Hugging Face backbones need `pip install 'foundation-model-head-training[hf]'`"
        ) from e


def _processor_settings(model_id: str, revision: str | None, trust_remote_code: bool) -> dict[str, Any]:
    from transformers import AutoImageProcessor

    out: dict[str, Any] = {}
    try:
        proc = AutoImageProcessor.from_pretrained(
            model_id, revision=revision, trust_remote_code=trust_remote_code
        )
    except Exception:
        try:
            from transformers import AutoVideoProcessor

            proc = AutoVideoProcessor.from_pretrained(model_id, revision=revision)
        except Exception:
            return out
    mean, std = getattr(proc, "image_mean", None), getattr(proc, "image_std", None)
    if mean is not None and std is not None:
        out["mean"], out["std"] = tuple(float(v) for v in mean), tuple(float(v) for v in std)
    crop, size = getattr(proc, "crop_size", None), getattr(proc, "size", None)

    def _side(d: Any) -> int | None:
        if d is None:
            return None
        if isinstance(d, int):
            return d
        if isinstance(d, dict):
            return d.get("height") or d.get("shortest_edge") or d.get("width")
        return getattr(d, "height", None) or getattr(d, "shortest_edge", None)

    if crop is not None and getattr(proc, "do_center_crop", True):
        out["image_size"] = _side(crop)
        out["resize_size"] = _side(size)
    elif size is not None:
        out["image_size"] = _side(size)
    return {k: v for k, v in out.items() if v is not None}


class HFBackbone(Backbone):
    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        name: str | None = None,
        image_size: int | None = None,
        family: str = "",
        trust_remote_code: bool = False,
        num_frames: int | None = None,
        dtype: str = "float32",
        **_: Any,
    ):
        _require_transformers()
        from transformers import AutoConfig, AutoModel

        cfg = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
        torch_dtype = getattr(torch, dtype)
        model = AutoModel.from_pretrained(
            model_id, revision=revision, trust_remote_code=trust_remote_code, dtype=torch_dtype
        ).eval()

        kind = "generic"
        text_model = None
        vision_cfg = getattr(cfg, "vision_config", None)
        if vision_cfg is not None and hasattr(model, "vision_model"):
            kind = "dual"  # CLIP / SigLIP style: keep the full model for text + projection
            text_model = model
            core_cfg = vision_cfg
        else:
            core_cfg = cfg
        mtype = getattr(cfg, "model_type", "")
        if mtype.startswith("vjepa"):
            kind = "vjepa"
        if trust_remote_code and "radio" in model_id.lower():
            kind = "radio"

        proc = _processor_settings(model_id, revision, trust_remote_code)
        patch = getattr(core_cfg, "patch_size", 16)
        if isinstance(patch, (list, tuple)):
            patch = patch[0]
        size = image_size or proc.get("image_size") or getattr(core_cfg, "image_size", 224) or 224
        if isinstance(size, (list, tuple)):
            size = size[0]
        resize = proc.get("resize_size") if image_size is None else round(image_size * 256 / 224)
        if resize is not None and resize < size:
            resize = None
        layers = getattr(core_cfg, "num_hidden_layers", 0) or getattr(core_cfg, "depth", 0) or 1
        dim = getattr(core_cfg, "hidden_size", 0) or getattr(core_cfg, "embed_dim", 0)
        is_video = kind == "vjepa"
        frames = num_frames or (getattr(cfg, "tubelet_size", 2) if is_video else 1)
        spec = BackboneSpec(
            name=name or model_id,
            source="hf",
            model_id=model_id,
            revision=revision,
            embed_dim=int(dim),
            num_layers=int(layers),
            patch_size=int(patch),
            image_size=int(size),
            resize_size=resize,
            mean=proc.get("mean", IMAGENET_MEAN),
            std=proc.get("std", IMAGENET_STD),
            modality="video" if is_video else "image",
            num_frames=int(frames),
            family=family,
            extra={"model_type": mtype, "dtype": dtype},
        )
        super().__init__(spec)
        self.kind = kind
        self.text_model = text_model
        self.model = model.vision_model if kind == "dual" else model
        self._dtype = torch_dtype
        self._tokenizer = None
        self._model_id, self._revision = model_id, revision

    # ------------------------------------------------------------------ vision
    def forward_tokens(self, pixels: torch.Tensor, layers: list[int]) -> TokenOutput:
        idx = self.normalize_layers(layers)
        pixels = pixels.to(self._dtype)
        p = self.spec.patch_size
        last = self.spec.num_layers - 1
        need_hidden = any(i != last for i in idx)
        pooled = None

        if self.kind == "radio":
            out = self.model(pixels)
            summary, feats = (
                (out[0], out[1]) if isinstance(out, (tuple, list)) else (out.summary, out.features)
            )
            g = (pixels.shape[-2] // p, pixels.shape[-1] // p)
            return TokenOutput(hidden=[feats] * len(idx), layers=idx, grid=g, pooled=summary)

        if self.kind == "vjepa":
            out = self.model(
                pixel_values_videos=pixels, output_hidden_states=need_hidden, skip_predictor=True
            )
            t = max(1, pixels.shape[1] // getattr(self.model.config, "tubelet_size", 2))
            grid: tuple[int, ...] = (t, pixels.shape[-2] // p, pixels.shape[-1] // p)
        else:
            kwargs: dict[str, Any] = {"pixel_values": pixels, "output_hidden_states": need_hidden}
            if self.spec.extra.get("model_type", "") in (
                "dinov2",
                "dinov2_with_registers",
                "vit",
                "ijepa",
                "clip",
                "siglip",
                "siglip2",
            ):
                kwargs["interpolate_pos_encoding"] = True
            try:
                out = self.model(**kwargs)
            except TypeError:
                kwargs.pop("interpolate_pos_encoding", None)
                out = self.model(**kwargs)
            grid = (pixels.shape[-2] // p, pixels.shape[-1] // p)
            pooled = getattr(out, "pooler_output", None)
            if self.kind == "dual" and pooled is not None:
                proj = getattr(self.text_model, "visual_projection", None)
                if proj is not None:
                    pooled = proj(pooled)

        hidden = []
        for i in idx:
            if i == last:
                hidden.append(out.last_hidden_state)
            else:
                hidden.append(out.hidden_states[i + 1])  # hidden_states[0] is the embedding output
        return TokenOutput(hidden=hidden, layers=idx, grid=grid, pooled=pooled)

    # ------------------------------------------------------------------ partial fine-tuning
    def _encoder_parts(self) -> tuple[Any, Any]:
        enc = getattr(self.model, "encoder", None)
        layers = getattr(enc, "layer", None) or getattr(enc, "layers", None)
        norm = getattr(self.model, "layernorm", None) or getattr(self.model, "post_layernorm", None)
        if layers is None or norm is None or self.kind not in ("generic",):
            raise NotImplementedError(
                f"partial fine-tuning supports ViT-style encoders (DINOv2, ViT, I-JEPA); not {self.spec.name}"
            )
        return layers, norm

    def top_blocks(self, start: int) -> list[torch.nn.Module]:
        layers, _ = self._encoder_parts()
        return list(layers[start:])

    def forward_from(self, hidden: torch.Tensor, start: int) -> torch.Tensor:
        layers, norm = self._encoder_parts()
        h = hidden.to(self._dtype)
        for blk in layers[start:]:
            out = blk(h)
            h = out[0] if isinstance(out, (tuple, list)) else out
        return norm(h)

    # ------------------------------------------------------------------ text (zero-shot init)
    @property
    def has_text(self) -> bool:
        return self.text_model is not None and hasattr(self.text_model, "get_text_features")

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        if not self.has_text:
            return super().encode_text(texts)
        from transformers import AutoTokenizer

        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_id, revision=self._revision)
        siglip = "siglip" in self.spec.extra.get("model_type", "")
        tok = self._tokenizer(
            texts,
            padding="max_length" if siglip else True,
            max_length=64 if siglip else None,
            truncation=True,
            return_tensors="pt",
        )
        feats = self.text_model.get_text_features(**tok)
        if not isinstance(feats, torch.Tensor):
            feats = getattr(feats, "pooler_output", feats[0])
        return feats.float()
