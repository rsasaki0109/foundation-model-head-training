"""End-to-end inference: image(s) -> frozen backbone -> trained head -> task outputs.

Also includes :class:`PolicyRunner`, a closed-loop helper for robots that keeps the
frame history a policy head was trained with, and ONNX export of heads or of the whole
image -> output pipeline.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backbones import Backbone, load_backbone, pool_tokens
from .heads import Head
from .store.compress import apply_pca, load_pca
from .tasks import Task
from .train.trainer import load_head
from .utils import resolve_device, write_json


def backbone_from_spec(spec: dict[str, Any], image_size: int | None = None) -> Backbone:
    name, source = spec.get("name", ""), spec.get("source")
    if source == "toy":
        return load_backbone(
            "toy-vit",
            image_size=spec.get("image_size"),
            dim=spec.get("embed_dim"),
            depth=spec.get("num_layers"),
            patch=spec.get("patch_size"),
        )
    try:
        bb = load_backbone(name, image_size=image_size)
    except KeyError:
        bb = load_backbone(f"{source}:{spec['model_id']}", image_size=image_size)
    bb.spec.resize_size = spec.get("resize_size")  # reproduce the exact training-time geometry
    return bb


class Predictor:
    def __init__(
        self,
        head: Head,
        task: Task,
        config: dict[str, Any],
        device: str = "auto",
        backbones: list[Backbone] | None = None,
        pca: dict[str, torch.Tensor] | None = None,
        run_dir: str | Path | None = None,
    ):
        self.head, self.task, self.config = head.eval(), task, config
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.pca = dict(pca or {})
        self.device = resolve_device(device)
        feats = config["features"]
        self.specs = [feats["backbone"]] + list(feats.get("fused", []))
        self.extracts = [feats["extract"]] + list(feats.get("fused_extract", []))
        self._backbones = backbones
        self.head.to(self.device)

    @classmethod
    def load(cls, run_dir: str | Path, device: str = "auto") -> Predictor:
        head, task, cfg = load_head(run_dir)
        return cls(head, task, cfg, device, pca=load_pca(run_dir), run_dir=run_dir)

    @property
    def backbones(self) -> list[Backbone]:
        if self._backbones is None:
            self._backbones = []
            for spec, ex in zip(self.specs, self.extracts):
                bb = backbone_from_spec(spec, ex.get("image_size"))
                if self.run_dir is not None and self.config.get("lora") and not self._backbones:
                    from .finetune import apply_lora_from_run

                    apply_lora_from_run(bb, self.run_dir, self.config)
                self._backbones.append(bb.to(self.device))
        return self._backbones

    @torch.inference_mode()
    def features(self, images: list[Any]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for i, (bb, ex) in enumerate(zip(self.backbones, self.extracts)):
            px = bb.preprocess(images).to(self.device)
            last = bb.normalize_layers([-1])[0]
            tok = bb.forward_tokens(px, ex.get("layers") or [-1])
            fields = pool_tokens(tok, ex.get("pool") or ["cls", "mean"], last, ex.get("patch_grid"))
            pre = "" if i == 0 else f"s{i}."
            out.update({pre + k: v.float() for k, v in fields.items()})
        return self._project(out)

    def _project(self, feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply the PCA projections of compressed feature stores (if the head used any)."""
        for name in list(feats):
            if f"{name}.mean" in self.pca:
                m, c = self.pca[f"{name}.mean"], self.pca[f"{name}.components"]
                feats[name] = apply_pca(feats[name], m.to(feats[name].device), c.to(feats[name].device))
        return feats

    @property
    def instructions(self) -> list[str] | None:
        """Language instructions a language-conditioned policy was trained with."""
        return self.task.cfg.get("instructions")

    def task_vector(self, task: str | int | list[Any] | None, n: int = 1) -> torch.Tensor:
        """One-hot ``task_onehot`` input for an instruction (text or index), repeated ``n`` times."""
        instr = self.instructions or []
        tasks = task if isinstance(task, (list, tuple)) else [task] * n
        out = torch.zeros(len(tasks), len(instr))
        for i, t in enumerate(tasks):
            if t is None:
                raise ValueError(f"this policy is language-conditioned; pass task= one of {instr}")
            if isinstance(t, (int, np.integer)):
                j = int(t)
            elif t in instr:
                j = instr.index(t)
            else:
                raise ValueError(f"unknown instruction {t!r}; trained with {instr}")
            out[i, j] = 1.0
        return out

    @torch.inference_mode()
    def predict_features(self, feats: dict[str, torch.Tensor]) -> dict[str, Any]:
        logits = self.head({k: v.to(self.device) for k, v in feats.items()})
        return self.task.postprocess(logits.cpu())

    def predict(self, images: Any, extras: dict[str, Any] | None = None, task: Any = None) -> dict[str, Any]:
        """Predict for a list of images (paths, PIL images or HxWx3 uint8 arrays).

        ``extras``: extra inputs such as ``{"state": ...}``; ``task``: the language instruction
        (or a list, one per image) for a language-conditioned policy.
        """
        if not isinstance(images, (list, tuple)):
            images = [images]
        images = [self._load(im) for im in images]
        feats = self.features(images)
        for k, v in (extras or {}).items():
            feats[k] = torch.as_tensor(np.asarray(v), dtype=torch.float32).reshape(len(images), -1)
        if "task_onehot" in self.head.inputs:
            feats["task_onehot"] = self.task_vector(task, len(images))
        if self.config.get("history"):
            raise RuntimeError("this head uses frame history; use PolicyRunner for closed-loop control")
        return self.predict_features(feats)

    __call__ = predict

    @staticmethod
    def _load(im: Any) -> Any:
        if isinstance(im, (str, Path)):
            from PIL import Image

            with Image.open(im) as f:
                return f.convert("RGB")
        return im

    def latency(self, image: Any = None, runs: int = 20, warmup: int = 3) -> dict[str, float]:
        """Median end-to-end latency (ms) for a single image -- what a robot loop cares about."""
        if image is None:
            s = self.specs[0].get("image_size", 224)
            image = np.random.default_rng(0).integers(0, 255, (s, s, 3), dtype=np.uint8)
        feats_t, total_t = [], []
        for i in range(warmup + runs):
            t0 = time.perf_counter()
            f = self.features([image])
            t1 = time.perf_counter()
            if self.config.get("history"):
                for name in list(f):
                    for key in self.head.inputs:
                        if key.startswith(name + "~h"):
                            f[key] = f[name].repeat(1, int(key.rsplit("~h", 1)[1]))
            for key, shape in self.head.inputs.items():
                if key not in f:
                    f[key] = torch.zeros(1, *shape)
            self.predict_features(f)
            t2 = time.perf_counter()
            if i >= warmup:
                feats_t.append(t1 - t0)
                total_t.append(t2 - t0)
        return {
            "backbone_ms": 1000 * float(np.median(feats_t)),
            "total_ms": 1000 * float(np.median(total_t)),
            "hz": 1.0 / float(np.median(total_t)),
        }

    def export_onnx(self, path: str | Path, opset: int = 17, full: bool = False) -> Path:
        """Export the head (features -> outputs) or, with ``full=True``, the whole pipeline
        (preprocessed pixels -> backbone -> pooling -> [PCA] -> head) as one ONNX graph.

        The full export also writes ``<path>.json`` describing the expected preprocessing,
        extra inputs and how to read the output, so it can run with ONNX Runtime alone on a
        robot or an edge device (no PyTorch).
        """
        if full:
            return self._export_full(Path(path), opset)
        path = Path(path)
        names = list(self.head.inputs)
        dummy = tuple(torch.zeros(1, *self.head.inputs[n]) for n in names)
        head = self.head.cpu()

        class _Wrap(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.head = head

            def forward(self, *xs: torch.Tensor) -> torch.Tensor:
                return self.head(dict(zip(names, xs)))

        torch.onnx.export(
            _Wrap().eval(),
            dummy,
            str(path),
            input_names=names,
            output_names=["output"],
            opset_version=opset,
            dynamic_axes={**{n: {0: "batch"} for n in names}, "output": {0: "batch"}},
            dynamo=False,
        )
        self.head.to(self.device)
        return path

    def _export_full(self, path: Path, opset: int) -> Path:
        if len(self.specs) > 1:
            raise NotImplementedError("full export supports a single backbone (no fusion)")
        if self.config.get("history"):
            raise NotImplementedError("full export of frame-history policies is not supported; export the head")
        bb = self.backbones[0].cpu().eval()
        ex = self.extracts[0]
        layers, pool, grid = ex.get("layers") or [-1], ex.get("pool") or ["cls", "mean"], ex.get("patch_grid")
        last = bb.normalize_layers([-1])[0]
        s = int(self.specs[0].get("image_size") or 224)
        pixels = bb.preprocess([np.zeros((s, s, 3), np.uint8)])
        with torch.inference_mode():
            tok0 = bb.forward_tokens(pixels, layers)
            probe = pool_tokens(tok0, pool, last, grid)
        static_grid = tuple(int(g) for g in tok0.grid)  # python ints -> constant kernels in the graph
        feat_names = [n for n in self.head.inputs if n in probe]
        extra_names = [n for n in self.head.inputs if n not in probe]
        head = self.head.cpu()
        pca = {k: v.cpu() for k, v in self.pca.items()}

        class _Full(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bb, self.head = bb, head

            def forward(self, px: torch.Tensor, *xs: torch.Tensor) -> torch.Tensor:
                tok = self.bb.forward_tokens(px, layers)
                tok.grid = static_grid
                f = pool_tokens(tok, pool, last, grid)
                feats = {}
                for n in feat_names:
                    v = f[n].float()
                    if f"{n}.mean" in pca:
                        v = apply_pca(v, pca[f"{n}.mean"], pca[f"{n}.components"])
                    feats[n] = v
                feats.update(dict(zip(extra_names, xs)))
                return self.head(feats)

        dummy = (pixels, *[torch.zeros(1, *self.head.inputs[n]) for n in extra_names])
        names = ["pixels", *extra_names]
        mha = getattr(torch.backends, "mha", None)  # fused transformer fast path has no ONNX op
        fast = mha.get_fastpath_enabled() if mha else None
        try:
            if mha:
                mha.set_fastpath_enabled(False)
            torch.onnx.export(
                _Full().eval(),
                dummy,
                str(path),
                input_names=names,
                output_names=["output"],
                opset_version=opset,
                dynamic_axes={**{n: {0: "batch"} for n in names}, "output": {0: "batch"}},
                dynamo=False,
            )
        finally:
            if mha:
                mha.set_fastpath_enabled(fast)
        spec = self.specs[0]
        write_json(
            path.with_suffix(path.suffix + ".json"),
            {
                "inputs": {
                    "pixels": {
                        "shape": [None, 3, s, s],
                        "layout": "NCHW float32 RGB",
                        "preprocess": f"resize shorter side to {spec.get('resize_size') or s} (bicubic), "
                        f"center-crop {s}x{s}, scale to [0,1], subtract mean, divide by std",
                        "resize_size": spec.get("resize_size") or s,
                        "image_size": s,
                        "mean": spec.get("mean"),
                        "std": spec.get("std"),
                    },
                    **{n: {"shape": [None, *self.head.inputs[n]]} for n in extra_names},
                },
                "output": "raw head output; apply the task postprocessing described in `task`",
                "task": self.task.state(),
                "backbone": spec.get("name"),
            },
        )
        self.head.to(self.device)
        return path


class PolicyRunner:
    """Closed-loop wrapper for policy heads.

    >>> runner = PolicyRunner(Predictor.load("runs/reach"))
    >>> runner.reset()
    >>> chunk = runner.step(camera_image, state=robot_state)   # (H, A) actions
    """

    def __init__(self, predictor: Predictor, execute: int = 1):
        if predictor.task.name != "policy":
            raise ValueError("PolicyRunner needs a head trained with task=policy")
        self.p = predictor
        self.k = int(predictor.config.get("history") or 0)
        self.execute = execute
        self.reset()

    def reset(self) -> None:
        self._hist: deque[dict[str, torch.Tensor]] = deque(maxlen=max(1, self.k))
        self._queue: deque[np.ndarray] = deque()

    def step(self, image: Any, state: Any = None, task: Any = None) -> np.ndarray:
        """Return the full predicted action chunk for the current observation.

        ``task``: language instruction for language-conditioned policies (text or index).
        """
        feats = self.p.features([Predictor._load(image)])
        if self.k:
            if not self._hist:
                for _ in range(self.k):
                    self._hist.append(feats)
            for name in list(feats):
                key = f"{name}~h{self.k}"
                if key in self.p.head.inputs:
                    feats[key] = torch.cat([h[name] for h in reversed(self._hist)], -1)
            self._hist.append({k: v for k, v in feats.items() if "~h" not in k})
        if state is not None:
            feats["state"] = torch.as_tensor(np.asarray(state), dtype=torch.float32).reshape(1, -1)
        if "task_onehot" in self.p.head.inputs:
            feats["task_onehot"] = self.p.task_vector(task, 1)
        return self.p.predict_features(feats)["actions"][0].numpy()

    def act(self, image: Any, state: Any = None, task: Any = None) -> np.ndarray:
        """Receding-horizon control: re-plan every ``execute`` steps, return one action."""
        if not self._queue:
            chunk = self.step(image, state, task)
            self._queue.extend(chunk[: self.execute])
        else:  # keep history up to date even when not re-planning
            if self.k:
                feats = self.p.features([Predictor._load(image)])
                self._hist.append(feats)
        return self._queue.popleft()
