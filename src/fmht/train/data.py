"""Feature batches straight from a FeatureStore -- no DataLoader, no per-sample Python.

Features stay in their *storage* dtype (fp16/bf16/int8) in RAM and are decoded per batch,
so a 1M x 768 fp16 store needs ~1.5 GB instead of 3 GB. When the store does not fit,
batches are gathered from memory-mapped files with sorted indices (page-cache friendly).
Several stores (e.g. DINOv2 + SigLIP 2 features of the same images) can be fused: fields
of store ``i > 0`` are exposed as ``s{i}.{field}``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..store import FeatureStore
from ..store.featurestore import dequantize, to_device_raw


def _available_ram_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return 8 * 1024**3


class FeatureData:
    def __init__(
        self,
        stores: FeatureStore | list[FeatureStore],
        fields: list[str],
        indices: np.ndarray | None = None,
        in_memory: bool | str = "auto",
        extras: list[str] | None = None,
        history: int = 0,
        tasks: list[str] | None = None,
    ):
        self.stores = stores if isinstance(stores, list) else [stores]
        base = self.stores[0]
        for s in self.stores[1:]:
            if s.n != base.n:
                raise ValueError(f"cannot fuse stores with different sizes ({s.n} vs {base.n})")
            if s.keys() != base.keys():
                raise ValueError("cannot fuse stores whose samples are in a different order")
        self.indices = np.arange(base.n) if indices is None else np.asarray(indices)
        self.views = min(s.views for s in self.stores)
        self.fields = list(fields)
        self.extras = [e for e in (extras or []) if e in base.extras]
        self.history = history
        self._src: dict[str, tuple[FeatureStore, str]] = {}
        for name in self.fields:
            store, raw = self._locate(name)
            self._src[name] = (store, raw)
        sel_bytes = 0
        for name in self.fields:
            st, raw = self._src[name]
            info = st.fields[raw]
            itemsize = 1 if info["dtype"] == "int8" else (4 if info["dtype"] == "float32" else 2)
            sel_bytes += self.views * len(self.indices) * int(np.prod(info["shape"])) * itemsize
        if in_memory == "auto":
            # loading peaks at about twice the data (fancy-indexed copy + tensor), keep headroom
            in_memory = sel_bytes < 0.25 * _available_ram_bytes()
        self.in_memory = bool(in_memory)
        self.bytes = sel_bytes
        self._ram: dict[str, tuple[Any, Any]] = {}
        sel = self.indices
        for name in self.fields:
            st, raw = self._src[name]
            data, scale = st.raw(raw)
            if self.in_memory:
                d = to_device_raw(data[: self.views, sel], st.fields[raw]["dtype"])
                s = None if scale is None else torch.from_numpy(np.array(scale[: self.views, sel]))
                self._ram[name] = (d, s)
        self._extras = {e: torch.from_numpy(np.array(base.extra(e)[sel])) for e in self.extras}
        # language conditioning: one-hot over the *training* task list (``tasks``), remapped by
        # instruction text so splits with different task tables still line up
        self.tasks = tasks
        if tasks is not None and "task_index" in self._extras:
            own = base.meta.get("dataset", {}).get("meta", {}).get("tasks") or tasks
            remap = torch.tensor([tasks.index(t) if t in tasks else -1 for t in own], dtype=torch.long)
            ti = remap[self._extras["task_index"].long().clamp(0, len(own) - 1)]
            self._task_onehot = torch.zeros(len(ti), len(tasks))
            ok = ti >= 0  # unseen instructions get an all-zero vector
            self._task_onehot[ok.nonzero()[:, 0], ti[ok]] = 1.0
        else:
            self._task_onehot = None
        t = base.targets()
        self._targets = None if t is None else np.asarray(t[sel])
        self._hist = self._history_map() if history > 0 else None

    def _locate(self, name: str) -> tuple[FeatureStore, str]:
        if name.startswith("s") and "." in name and name.split(".", 1)[0][1:].isdigit():
            i, raw = name.split(".", 1)
            return self.stores[int(i[1:])], raw
        return self.stores[0], name

    def _history_map(self) -> np.ndarray:
        """(n, history) positions of previous frames (clamped to episode start)."""
        base = self.stores[0]
        if "episode_index" not in base.extras:
            raise ValueError("history>0 needs an episode dataset (episode_index extra)")
        ep = base.extra("episode_index")[self.indices]
        fr = base.extra("frame_index")[self.indices]
        pos = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(ep, fr))}
        frames = np.sort(np.unique(fr))
        stride = int(np.min(np.diff(frames))) if len(frames) > 1 else 1
        out = np.zeros((len(self.indices), self.history), np.int64)
        for i, (e, f) in enumerate(zip(ep, fr)):
            last = i
            for j in range(1, self.history + 1):
                last = pos.get((int(e), int(f) - j * stride), last)
                out[i, j - 1] = last
        return out

    # ------------------------------------------------------------------ api
    def __len__(self) -> int:
        return len(self.indices)

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        out = {}
        for name in self.fields:
            st, raw = self._src[name]
            shape = tuple(st.fields[raw]["shape"])
            out[name] = shape
            if self._hist is not None and len(shape) == 1:
                out[f"{name}~h{self.history}"] = (shape[0] * self.history,)
        for e in self.extras:
            if e not in ("episode_index", "frame_index", "action_pad", "task_index"):
                out[e] = tuple(self._extras[e].shape[1:]) or (1,)
        if self._task_onehot is not None:
            out["task_onehot"] = (self._task_onehot.shape[1],)
        return out

    def _gather(self, name: str, pos: np.ndarray, views: np.ndarray) -> torch.Tensor:
        st, raw = self._src[name]
        dtype = st.fields[raw]["dtype"]
        if self.in_memory:
            d, s = self._ram[name]
            pt, vt = torch.from_numpy(pos), torch.from_numpy(views)
            x = d[vt, pt]
            if dtype == "int8":
                return x.float() * s[vt, pt].float()
            return x.float()
        data, scale = st.raw(raw)
        gi = self.indices[pos]
        order = np.argsort(gi, kind="stable")
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        d = data[views[order], gi[order]][inv]
        s = None if scale is None else scale[views[order], gi[order]][inv]
        return dequantize(d, dtype, s)

    def get(self, pos: np.ndarray, views: np.ndarray | None = None) -> dict[str, torch.Tensor]:
        pos = np.asarray(pos)
        views = np.zeros(len(pos), np.int64) if views is None else np.asarray(views)
        out = {name: self._gather(name, pos, views) for name in self.fields}
        if self._hist is not None:
            hp = self._hist[pos]  # (b, k)
            for name in self.fields:
                if out[name].dim() == 2:
                    prev = [self._gather(name, hp[:, j], views) for j in range(self.history)]
                    out[f"{name}~h{self.history}"] = torch.cat(prev, -1)
        pt = torch.from_numpy(pos)
        for e in self.extras:
            v = self._extras[e][pt]
            out[e] = v.float().reshape(len(pos), -1) if e not in ("action_pad",) else v.float()
        if self._task_onehot is not None:
            out["task_onehot"] = self._task_onehot[pt]
        return out

    def targets(self, pos: np.ndarray | None = None) -> np.ndarray:
        if self._targets is None:
            raise ValueError("this feature store has no targets")
        return self._targets if pos is None else self._targets[pos]

    def all(self, views: int | None = None) -> dict[str, torch.Tensor]:
        """Every sample (optionally every cached view, stacked) -- for full-batch solvers."""
        pos = np.arange(len(self))
        if not views or views <= 1:
            return self.get(pos)
        parts = [self.get(pos, np.full(len(pos), v)) for v in range(min(views, self.views))]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def stats(
        self, names: list[str], max_samples: int = 50_000
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        rng = np.random.default_rng(0)
        pos = (
            np.arange(len(self))
            if len(self) <= max_samples
            else np.sort(rng.choice(len(self), max_samples, replace=False))
        )
        batch = self.get(pos)
        out = {}
        for n in names:
            x = batch[n].float()
            x = x.reshape(-1, x.shape[-1])
            out[n] = (x.mean(0), x.std(0).clamp(min=1e-6))
        return out
