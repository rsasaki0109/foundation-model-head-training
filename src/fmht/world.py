"""Feature-space world models: predict the next frozen embedding from the current one and an action.

DINO-WM (Zhou et al., 2024) showed that a dynamics model trained purely in the latent space
of a frozen DINOv2 encoder supports zero-shot planning: no pixel reconstruction, no reward,
just ``z_{t+k} = f(z_t, a_t..a_{t+k-1})`` plus a goal embedding. Here that recipe is applied
to any feature store extracted from robot episodes (``episodes:`` or ``lerobot:``), so it
trains on a CPU in seconds (closed-form ridge) to minutes (MLP):

>>> wm, metrics = fit_world_model("feats/reach", field="cls", horizon=1)
>>> metrics["val_r2_delta"], metrics["val_mse_vs_copy"]   # beats "nothing changes"?
>>> a = wm.plan(z_now, z_goal, horizon=5)                  # CEM in feature space

Pairs are formed within episodes; the action input is the first ``horizon`` steps of the
store's action chunk targets (extract with ``chunk >= horizon``). The model predicts the
*change* of the standardised embedding, so "copy the current frame" is the zero baseline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .store import FeatureStore
from .train.trainer import split_indices
from .utils import write_json


def transition_pairs(store: FeatureStore, horizon: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Indices (i, j) such that j is ``horizon`` frames after i in the same episode."""
    if "episode_index" not in store.extras or "frame_index" not in store.extras:
        raise ValueError("a world model needs an episode store (episode_index / frame_index extras)")
    ep, fr = store.extra("episode_index"), store.extra("frame_index")
    frames = np.unique(fr)
    stride = int(np.min(np.diff(frames))) if len(frames) > 1 else 1
    pos = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(ep, fr))}
    src, dst = [], []
    for i, (e, f) in enumerate(zip(ep, fr)):
        j = pos.get((int(e), int(f) + horizon * stride))
        if j is not None:
            src.append(i)
            dst.append(j)
    return np.asarray(src, np.int64), np.asarray(dst, np.int64)


@dataclass
class WorldModel:
    field: str
    horizon: int
    z_mean: torch.Tensor
    z_std: torch.Tensor
    a_mean: torch.Tensor
    a_std: torch.Tensor
    kind: str = "ridge"
    weight: torch.Tensor | None = None  # ridge: (Dz + Da [+ Dz*Da] + 1, Dz)
    net: nn.Module | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ prediction
    def _inputs(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zn = (z.flatten(1) - self.z_mean) / self.z_std
        an = (a.flatten(1) - self.a_mean) / self.a_std
        return zn, an

    def _design(self, zn: torch.Tensor, an: torch.Tensor) -> torch.Tensor:
        parts = [zn, an]
        if self.kind == "bilinear":  # the effect of an action depends on the state: z (x) a
            parts.append((zn[:, :, None] * an[:, None, :]).flatten(1))
        return torch.cat([*parts, torch.ones(len(zn), 1, dtype=zn.dtype)], -1)

    def _delta(self, zn: torch.Tensor, an: torch.Tensor) -> torch.Tensor:
        if self.kind in ("ridge", "bilinear"):
            return self._design(zn, an) @ self.weight
        assert self.net is not None
        return self.net(torch.cat([zn, an], -1))

    @torch.no_grad()
    def predict(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Next embedding(s) after applying ``a`` (B, horizon * A) from ``z`` (B, Dz)."""
        z = torch.as_tensor(z, dtype=torch.float32)
        a = torch.as_tensor(a, dtype=torch.float32)
        zn, an = self._inputs(z, a)
        return ((zn + self._delta(zn, an)) * self.z_std + self.z_mean).view_as(z)

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Autoregressive rollout. ``actions``: (B, T, horizon * A) -> (B, T, Dz) embeddings."""
        z = torch.as_tensor(z0, dtype=torch.float32).flatten(1)
        out = []
        for t in range(actions.shape[1]):
            z = self.predict(z, actions[:, t])
            out.append(z)
        return torch.stack(out, 1)

    @torch.no_grad()
    def plan(
        self,
        z0: Any,
        z_goal: Any,
        steps: int = 5,
        samples: int = 256,
        iters: int = 4,
        elite: int = 32,
        seed: int = 0,
        action_low: Any = None,
        action_high: Any = None,
    ) -> np.ndarray:
        """Cross-entropy method in feature space: the action sequence (steps, horizon * A)
        whose rollout ends closest to ``z_goal``; execute the first entry and re-plan (MPC)."""
        g = torch.Generator().manual_seed(seed)
        z0 = torch.as_tensor(np.asarray(z0), dtype=torch.float32).reshape(1, -1)
        zg = torch.as_tensor(np.asarray(z_goal), dtype=torch.float32).reshape(1, -1)
        da = self.a_mean.numel()
        mu = self.a_mean.expand(steps, da).clone()
        sd = (self.a_std * 1.0).expand(steps, da).clone()
        lo = None if action_low is None else torch.as_tensor(np.asarray(action_low), dtype=torch.float32)
        hi = None if action_high is None else torch.as_tensor(np.asarray(action_high), dtype=torch.float32)
        best = mu
        for _ in range(iters):
            acts = mu + sd * torch.randn(samples, steps, da, generator=g)
            if lo is not None or hi is not None:
                acts = acts.clamp(min=lo, max=hi)
            zt = self.rollout(z0.expand(samples, -1), acts)[:, -1]
            cost = (((zt - zg) / self.z_std) ** 2).mean(-1)
            idx = cost.argsort()[:elite]
            el = acts[idx]
            mu, sd = el.mean(0), el.std(0).clamp(min=1e-4)
            best = el[0]
        return best.numpy()

    # ------------------------------------------------------------------ persistence
    def save(self, out_dir: str | Path) -> Path:
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        t = {"z_mean": self.z_mean, "z_std": self.z_std, "a_mean": self.a_mean, "a_std": self.a_std}
        if self.weight is not None:
            t["weight"] = self.weight
        if self.net is not None:
            t.update({f"net.{k}": v for k, v in self.net.state_dict().items()})
        save_file({k: v.contiguous() for k, v in t.items()}, str(out / "world.safetensors"))
        write_json(out / "world.json", {"field": self.field, "horizon": self.horizon, "kind": self.kind, **self.meta})
        return out

    @classmethod
    def load(cls, run_dir: str | Path) -> WorldModel:
        from safetensors.torch import load_file

        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "world.json").read_text())
        t = load_file(str(run_dir / "world.safetensors"))
        net = None
        if cfg["kind"] == "mlp":
            dz, da = t["z_mean"].numel(), t["a_mean"].numel()
            net = _mlp(dz + da, dz, cfg.get("hidden", 512), cfg.get("depth", 2))
            net.load_state_dict({k[4:]: v for k, v in t.items() if k.startswith("net.")})
            net.eval()
        meta = {k: v for k, v in cfg.items() if k not in ("field", "horizon", "kind")}
        return cls(cfg["field"], cfg["horizon"], t["z_mean"], t["z_std"], t["a_mean"], t["a_std"],
                   cfg["kind"], t.get("weight"), net, meta)


def _mlp(din: int, dout: int, hidden: int, depth: int) -> nn.Module:
    layers: list[nn.Module] = []
    d = din
    for _ in range(depth - 1):
        layers += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden)]
        d = hidden
    last = nn.Linear(d, dout)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


def _metrics(pred_delta: torch.Tensor, true_delta: torch.Tensor, zn: torch.Tensor) -> dict[str, float]:
    mse = ((pred_delta - true_delta) ** 2).mean().item()
    copy = (true_delta**2).mean().item()  # predicting "no change"
    var = true_delta.var(0, unbiased=False).sum().clamp(min=1e-12)
    r2 = 1 - ((pred_delta - true_delta) ** 2).mean(0).sum() / var
    zp, zt = zn + pred_delta, zn + true_delta
    cos = torch.nn.functional.cosine_similarity(zp, zt, -1).mean().item()
    return {"mse": mse, "mse_copy": copy, "mse_vs_copy": mse / max(copy, 1e-12), "r2_delta": r2.item(), "cos": cos}


def fit_world_model(
    store: str | Path | FeatureStore,
    field: str = "cls",
    horizon: int = 1,
    kind: str = "ridge",
    val_fraction: float = 0.1,
    lambdas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
    hidden: int = 512,
    depth: int = 2,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    seed: int = 0,
    out_dir: str | Path | None = None,
) -> tuple[WorldModel, dict[str, float]]:
    """Fit ``z_{t+horizon} - z_t = f(z_t, a_t..a_{t+horizon-1})`` on an episode feature store.

    ``kind``: ``ridge`` (linear in [z, a]), ``bilinear`` (adds z (x) a: the effect of an action
    depends on the state, e.g. *where* the gripper is; closed form, usually the best choice)
    or ``mlp``.

    Validation is split by episode. Reported metrics compare with the copy baseline
    (``mse_vs_copy`` < 1 means the model knows more than "nothing changes").
    """
    st = store if isinstance(store, FeatureStore) else FeatureStore.open(store)
    if field not in st.fields:
        raise KeyError(f"field {field!r} not in store (have {list(st.fields)})")
    targets = st.targets()
    if targets is None or targets.ndim != 3:
        raise ValueError("need action-chunk targets (N, H, A): extract an episode / LeRobot store")
    if targets.shape[1] < horizon:
        raise ValueError(f"action chunk {targets.shape[1]} shorter than horizon {horizon}; extract with chunk>={horizon}")
    src, dst = transition_pairs(st, horizon)
    tr_idx, va_idx = split_indices(st, val_fraction, seed)
    tr_set = set(tr_idx.tolist())
    is_tr = np.array([s in tr_set for s in src])
    z = st.load(field).flatten(1)  # (N, Dz)
    a = torch.from_numpy(np.array(targets[:, :horizon], np.float32)).flatten(1)  # (N, horizon*A)

    def part(mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s, d = torch.from_numpy(src[mask]), torch.from_numpy(dst[mask])
        return z[s], a[s], z[d]

    z0, a0, z1 = part(is_tr)
    zv0, av0, zv1 = part(~is_tr)
    if len(z0) == 0 or len(zv0) == 0:
        raise ValueError("not enough transitions for a train/val split")
    z_mean, z_std = z0.mean(0), z0.std(0).clamp(min=1e-6)
    a_mean, a_std = a0.mean(0), a0.std(0).clamp(min=1e-6)
    wm = WorldModel(field, horizon, z_mean, z_std, a_mean, a_std, kind)
    zn, an = wm._inputs(z0, a0)
    dn = (z1 - z0) / z_std
    zvn, avn = wm._inputs(zv0, av0)
    dvn = (zv1 - zv0) / z_std

    if kind in ("ridge", "bilinear"):
        x = wm._design(zn, an).double()
        xv = wm._design(zvn, avn).double()
        dual = x.shape[1] > len(x)  # more features than transitions: kernel form
        if dual:
            evals, evecs = torch.linalg.eigh(x @ x.T)
            proj = evecs.T @ dn.double()
        else:
            evals, evecs = torch.linalg.eigh(x.T @ x)
            proj = evecs.T @ (x.T @ dn.double())
        best = None
        for lam in lambdas:
            inner = evecs @ (proj / (evals.clamp(min=0) + lam)[:, None])
            w = x.T @ inner if dual else inner
            err = ((xv @ w - dvn.double()) ** 2).mean().item()
            if best is None or err < best[0]:
                best = (err, lam, w)
        assert best is not None
        wm.weight = best[2].float()
        wm.meta["lambda"] = best[1]
    elif kind == "mlp":
        torch.manual_seed(seed)
        net = _mlp(zn.shape[1] + an.shape[1], zn.shape[1], hidden, depth)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        xin, xv = torch.cat([zn, an], -1), torch.cat([zvn, avn], -1)
        best_state, best_err = None, float("inf")
        g = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(xin), generator=g)
            for s in range(0, len(xin), batch_size):
                b = perm[s : s + batch_size]
                loss = ((net(xin[b]) - dn[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                err = ((net(xv) - dvn) ** 2).mean().item()
            if err < best_err:
                best_err, best_state = err, {k: v.clone() for k, v in net.state_dict().items()}
        assert best_state is not None
        net.load_state_dict(best_state)
        net.eval()
        wm.net = net
        wm.meta.update({"hidden": hidden, "depth": depth})
    else:
        raise ValueError(f"unknown world model kind {kind!r} (ridge | bilinear | mlp)")

    with torch.no_grad():
        m_tr = _metrics(wm._delta(zn, an), dn, zn)
        m_va = _metrics(wm._delta(zvn, avn), dvn, zvn)
        # action ablation: same model with the action input at its mean -- does it use actions?
        m_va["mse_mean_action"] = _metrics(wm._delta(zvn, torch.zeros_like(avn)), dvn, zvn)["mse"]
    metrics = {**{f"train_{k}": v for k, v in m_tr.items()}, **{f"val_{k}": v for k, v in m_va.items()}}
    metrics.update({"train_pairs": len(z0), "val_pairs": len(zv0)})
    wm.meta.update({"backbone": st.backbone.get("name"), "metrics": metrics})
    if out_dir:
        wm.save(out_dir)
    return wm, metrics
