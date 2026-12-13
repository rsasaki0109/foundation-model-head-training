"""Downstream tasks: target preparation, loss, metrics and output post-processing.

Each task is a small, self-contained object so that new tasks (e.g. depth, keypoints,
reward models) can be added without touching the trainer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


class Task:
    name = "base"
    primary = "loss"
    mode = "min"  # whether the primary metric should be minimised or maximised
    dense = False

    def __init__(self, **cfg: Any):
        self.cfg = cfg

    # set up from training targets (class count, normalisation, ...)
    def fit(self, targets: np.ndarray, meta: dict[str, Any]) -> None:
        pass

    @property
    def out_dim(self) -> int:
        raise NotImplementedError

    def encode_targets(self, t: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(t)

    def loss(self, pred: torch.Tensor, target: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def metrics(
        self, pred: torch.Tensor, target: torch.Tensor, batch: dict[str, torch.Tensor]
    ) -> dict[str, float]:
        raise NotImplementedError

    def postprocess(self, pred: torch.Tensor) -> dict[str, Any]:
        return {"output": pred}

    def state(self) -> dict[str, Any]:
        return {"name": self.name, **self.cfg}

    def better(self, a: float, b: float) -> bool:
        return a > b if self.mode == "max" else a < b


class Classification(Task):
    name, primary, mode = "classification", "acc", "max"

    def fit(self, targets: np.ndarray, meta: dict[str, Any]) -> None:
        classes = self.cfg.get("classes") or meta.get("classes")
        n = len(classes) if classes else int(targets.max()) + 1
        self.cfg.setdefault("classes", classes or [str(i) for i in range(n)])
        self.cfg.setdefault("label_smoothing", 0.0)

    @property
    def out_dim(self) -> int:
        return len(self.cfg["classes"])

    def encode_targets(self, t: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(t, dtype=torch.long)

    def loss(self, pred, target, batch):
        if target.is_floating_point():  # soft targets from mixup
            return torch.sum(-target * F.log_softmax(pred, -1), -1).mean()
        return F.cross_entropy(pred, target, label_smoothing=self.cfg.get("label_smoothing", 0.0))

    def metrics(self, pred, target, batch):
        c = pred.shape[-1]
        top1 = pred.argmax(-1)
        out = {"acc": (top1 == target).float().mean().item(), "nll": F.cross_entropy(pred, target).item()}
        if c > 5:
            out["top5"] = (pred.topk(5, -1).indices == target[:, None]).any(-1).float().mean().item()
        f1 = []
        for k in range(c):
            tp = ((top1 == k) & (target == k)).sum().item()
            fp = ((top1 == k) & (target != k)).sum().item()
            fn = ((top1 != k) & (target == k)).sum().item()
            if tp + fp + fn:
                f1.append(2 * tp / (2 * tp + fp + fn))
        out["macro_f1"] = float(np.mean(f1)) if f1 else 0.0
        return out

    def postprocess(self, pred):
        p = pred.softmax(-1)
        idx = p.argmax(-1)
        classes = self.cfg["classes"]
        return {"probs": p, "index": idx, "label": [classes[i] for i in idx.tolist()]}


class MultiLabel(Task):
    name, primary, mode = "multilabel", "mAP", "max"

    def fit(self, targets, meta):
        self.cfg.setdefault("classes", meta.get("classes") or [str(i) for i in range(targets.shape[-1])])

    @property
    def out_dim(self) -> int:
        return len(self.cfg["classes"])

    def encode_targets(self, t):
        return torch.as_tensor(t, dtype=torch.float32)

    def loss(self, pred, target, batch):
        return F.binary_cross_entropy_with_logits(pred, target)

    def metrics(self, pred, target, batch):
        aps = []
        for k in range(target.shape[1]):
            y = target[:, k]
            if y.sum() == 0:
                continue
            order = pred[:, k].argsort(descending=True)
            ys = y[order]
            prec = ys.cumsum(0) / torch.arange(1, len(ys) + 1)
            aps.append((prec * ys).sum().item() / ys.sum().item())
        hard = (pred > 0).float()
        tp = (hard * target).sum()
        f1 = (2 * tp / (hard.sum() + target.sum()).clamp(min=1)).item()
        return {"mAP": float(np.mean(aps)) if aps else 0.0, "f1": f1}

    def postprocess(self, pred):
        p = pred.sigmoid()
        return {
            "probs": p,
            "labels": [[c for c, v in zip(self.cfg["classes"], row) if v > 0.5] for row in p.tolist()],
        }


class Regression(Task):
    """Multi-output regression with targets standardised on the training split."""

    name, primary, mode = "regression", "mae", "min"

    def fit(self, targets, meta):
        t = targets.reshape(len(targets), -1).astype(np.float64)
        self.cfg.setdefault("mean", t.mean(0).tolist())
        self.cfg.setdefault("std", (t.std(0) + 1e-6).tolist())
        self.cfg.setdefault("shape", list(targets.shape[1:]))
        self.cfg.setdefault("loss", "mse")
        self.cfg.setdefault("target_names", meta.get("target_names"))

    @property
    def out_dim(self) -> int:
        return len(self.cfg["mean"])

    def _norm(self, t: torch.Tensor) -> torch.Tensor:
        m, s = torch.tensor(self.cfg["mean"]), torch.tensor(self.cfg["std"])
        return (t.reshape(len(t), -1) - m) / s

    def denorm(self, p: torch.Tensor) -> torch.Tensor:
        m, s = torch.tensor(self.cfg["mean"]), torch.tensor(self.cfg["std"])
        return (p * s + m).reshape(len(p), *self.cfg["shape"])

    def encode_targets(self, t):
        return torch.as_tensor(t, dtype=torch.float32)

    def _elem_loss(self, pred, tn):
        kind = self.cfg.get("loss", "mse")
        if kind == "l1":
            return (pred - tn).abs()
        if kind == "huber":
            return F.smooth_l1_loss(pred, tn, reduction="none")
        return (pred - tn) ** 2

    def loss(self, pred, target, batch):
        return self._elem_loss(pred, self._norm(target)).mean()

    def metrics(self, pred, target, batch):
        p = self.denorm(pred).reshape(len(pred), -1)
        t = target.reshape(len(target), -1)
        mse = ((p - t) ** 2).mean().item()
        var = t.var(0, unbiased=False).sum().clamp(min=1e-12)
        r2 = 1 - ((p - t) ** 2).mean(0).sum() / var
        return {"mae": (p - t).abs().mean().item(), "mse": mse, "r2": r2.item()}

    def postprocess(self, pred):
        return {"output": self.denorm(pred)}


class Policy(Regression):
    """Behaviour cloning with action chunking: predict the next H actions (H, A).

    Padded steps past the end of an episode are masked out of the loss via the
    ``action_pad`` extra written by :class:`~fmht.data.EpisodeSource`.
    """

    name, primary, mode = "policy", "action_mae", "min"

    def fit(self, targets, meta):
        # normalise per action dimension (shared across the chunk)
        a = targets.reshape(-1, targets.shape[-1]).astype(np.float64)
        h = targets.shape[1]
        self.cfg.setdefault("mean", np.tile(a.mean(0), h).tolist())
        self.cfg.setdefault("std", np.tile(a.std(0) + 1e-6, h).tolist())
        self.cfg.setdefault("shape", list(targets.shape[1:]))
        self.cfg.setdefault("loss", "l1")

    def loss(self, pred, target, batch):
        el = self._elem_loss(pred, self._norm(target)).view(len(pred), *self.cfg["shape"])
        pad = batch.get("action_pad")
        if pad is None:
            return el.mean()
        w = (1 - pad).unsqueeze(-1).expand_as(el)
        return (el * w).sum() / w.sum().clamp(min=1)

    def metrics(self, pred, target, batch):
        p = self.denorm(pred)
        err = (p - target).abs()
        pad = batch.get("action_pad")
        w = torch.ones(err.shape[:2]) if pad is None else (1 - pad)
        w = w.unsqueeze(-1).expand_as(err)
        denom = w.sum().clamp(min=1)
        return {
            "action_mae": err[:, 0].mean().item(),  # the action that would be executed now
            "chunk_mae": ((err * w).sum() / denom).item(),
            "chunk_mse": ((err**2 * w).sum() / denom).item(),
        }

    def postprocess(self, pred):
        return {"actions": self.denorm(pred)}


class Segmentation(Task):
    """Semantic segmentation from patch tokens. Targets: (S,S) int masks, 255 = ignore."""

    name, primary, mode, dense = "segmentation", "miou", "max", True

    def fit(self, targets, meta):
        classes = self.cfg.get("classes") or meta.get("classes")
        valid = targets[targets != 255]
        n = len(classes) if classes else int(valid.max()) + 1
        self.cfg.setdefault("classes", classes or [str(i) for i in range(n)])

    @property
    def out_dim(self) -> int:
        return len(self.cfg["classes"])

    def encode_targets(self, t):
        return torch.as_tensor(t, dtype=torch.long)

    def _up(self, pred, size):
        return F.interpolate(pred, size=size, mode="bilinear", align_corners=False)

    def loss(self, pred, target, batch):
        return F.cross_entropy(self._up(pred, target.shape[-2:]), target, ignore_index=255)

    def metrics(self, pred, target, batch):
        lab = self._up(pred, target.shape[-2:]).argmax(1)
        valid = target != 255
        c = self.out_dim
        conf = torch.bincount(target[valid] * c + lab[valid], minlength=c * c).view(c, c).double()
        inter = conf.diag()
        union = conf.sum(0) + conf.sum(1) - inter
        iou = inter[union > 0] / union[union > 0]
        return {
            "miou": iou.mean().item() if len(iou) else 0.0,
            "pixel_acc": (inter.sum() / conf.sum().clamp(min=1)).item(),
        }

    def postprocess(self, pred):
        return {"mask_logits": pred, "mask": pred.argmax(1)}


class Depth(Task):
    """Dense regression (monocular depth, height, any per-pixel scalar) from patch tokens.

    Targets: (S, S) float maps; pixels that are NaN or <= ``min_valid`` are ignored. The head
    predicts a (B, 1, g, g) map of standardised (optionally log) depth that is upsampled to
    the target resolution for the loss and the metrics (AbsRel, RMSE, delta<1.25).
    """

    name, primary, mode, dense = "depth", "abs_rel", "min", True

    def fit(self, targets, meta):
        t = targets.astype(np.float64)
        valid = np.isfinite(t) & (t > self.cfg.get("min_valid", 0.0))
        self.cfg.setdefault("min_valid", 0.0)
        self.cfg.setdefault("log", True)
        v = np.log(t[valid]) if self.cfg["log"] else t[valid]
        self.cfg.setdefault("mean", float(v.mean()))
        self.cfg.setdefault("std", float(v.std() + 1e-6))

    @property
    def out_dim(self) -> int:
        return 1

    def encode_targets(self, t):
        return torch.as_tensor(t, dtype=torch.float32)

    def _valid(self, t: torch.Tensor) -> torch.Tensor:
        return torch.isfinite(t) & (t > self.cfg.get("min_valid", 0.0))

    def denorm(self, pred: torch.Tensor) -> torch.Tensor:
        """(B, 1, h, w) network output -> (B, h, w) depth."""
        z = pred[:, 0] * self.cfg["std"] + self.cfg["mean"]
        return z.exp() if self.cfg.get("log", True) else z

    def _up(self, pred, size):
        return F.interpolate(pred, size=size, mode="bilinear", align_corners=False)

    def loss(self, pred, target, batch):
        p = self._up(pred, target.shape[-2:])[:, 0]
        m = self._valid(target)
        t = torch.where(m, target, torch.ones_like(target))
        tn = ((t.log() if self.cfg.get("log", True) else t) - self.cfg["mean"]) / self.cfg["std"]
        return ((p - tn).abs() * m).sum() / m.sum().clamp(min=1)

    def metrics(self, pred, target, batch):
        d = self.denorm(self._up(pred, target.shape[-2:]))
        m = self._valid(target)
        p, t = d[m].clamp(min=1e-6), target[m]
        if t.numel() == 0:
            return {"abs_rel": float("nan"), "rmse": float("nan"), "delta1": float("nan")}
        ratio = torch.maximum(p / t, t / p)
        return {
            "abs_rel": ((p - t).abs() / t).mean().item(),
            "rmse": ((p - t) ** 2).mean().sqrt().item(),
            "delta1": (ratio < 1.25).float().mean().item(),
        }

    def postprocess(self, pred):
        return {"depth": self.denorm(pred)}


TASKS: dict[str, type[Task]] = {
    t.name: t for t in (Classification, MultiLabel, Regression, Policy, Segmentation, Depth)
}


def make_task(name: str | None, store_hint: str | None = None, **cfg: Any) -> Task:
    name = name or store_hint or "classification"
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    return TASKS[name](**cfg)


def task_from_state(state: dict[str, Any]) -> Task:
    state = dict(state)
    return TASKS[state.pop("name")](**state)
