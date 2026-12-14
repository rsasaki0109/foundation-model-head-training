"""On-disk feature store.

Layout of a store directory::

    meta.json                 # backbone spec, extraction config, dataset fingerprint, progress
    fields/<name>.npy         # (V, N, *shape) memory-mappable arrays (V = cached augmented views)
    fields/<name>.scale.npy   # per-vector scales when stored as int8
    extras/<name>.npy         # (N, *shape) per-sample side data (robot state, episode index, ...)
    targets.npy               # (N, ...) labels / regression targets / action chunks
    keys.txt                  # sample ids, one per line

Plain ``.npy`` was chosen deliberately: zero-copy ``np.load(mmap_mode="r")`` lets training
stream datasets larger than RAM, files are readable from any language, and the directory
can be pushed to the Hugging Face Hub as-is.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..utils import read_json, write_json

FORMAT_VERSION = 1
STORAGE_DTYPES = ("float32", "float16", "bfloat16", "int8")
_NP_DTYPE = {"float32": np.float32, "float16": np.float16, "bfloat16": np.uint16, "int8": np.int8}


def quantize(x: torch.Tensor, dtype: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Encode float features into a storage dtype. Returns (data, scale or None)."""
    x = x.detach().float().cpu()
    if dtype == "float32":
        return x.numpy(), None
    if dtype == "float16":
        return x.clamp(-65000, 65000).half().numpy(), None
    if dtype == "bfloat16":
        return x.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16), None
    if dtype == "int8":
        scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
        return q.numpy(), scale.half().numpy()
    raise ValueError(f"unknown storage dtype {dtype!r}; choose from {STORAGE_DTYPES}")


def dequantize(data: np.ndarray, dtype: str, scale: np.ndarray | None = None) -> torch.Tensor:
    """Decode stored features to float32 torch tensor."""
    arr = np.array(data, copy=True, order="C")  # memmap slices are read-only; copy once
    if dtype == "float32":
        return torch.from_numpy(arr.astype(np.float32, copy=False))
    if dtype == "float16":
        return torch.from_numpy(arr).float()
    if dtype == "bfloat16":
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16).float()
    if dtype == "int8":
        assert scale is not None
        return torch.from_numpy(arr).float() * torch.from_numpy(np.array(scale, copy=True)).float()
    raise ValueError(dtype)


def to_device_raw(data: np.ndarray, dtype: str) -> torch.Tensor:
    """Copy stored data into a torch tensor *without* decoding (keeps RAM at storage size)."""
    arr = np.array(data, copy=True, order="C")
    if dtype == "bfloat16":
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


class FeatureStore:
    """A directory of cached features for one (backbone, extraction config, dataset split)."""

    def __init__(self, path: str | Path, meta: dict[str, Any]):
        self.path = Path(path)
        self.meta = meta
        self._mm: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ creation / opening
    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        n: int,
        views: int,
        fields: dict[str, tuple[tuple[int, ...], str]],
        meta: dict[str, Any],
        targets: tuple[tuple[int, ...], str] | None = None,
        extras: dict[str, tuple[tuple[int, ...], str]] | None = None,
    ) -> FeatureStore:
        path = Path(path)
        (path / "fields").mkdir(parents=True, exist_ok=True)
        (path / "extras").mkdir(exist_ok=True)
        full = {
            "format_version": FORMAT_VERSION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n": n,
            "views": views,
            "fields": {k: {"shape": list(s), "dtype": d} for k, (s, d) in fields.items()},
            "targets": None if targets is None else {"shape": list(targets[0]), "dtype": targets[1]},
            "extras": {k: {"shape": list(s), "dtype": d} for k, (s, d) in (extras or {}).items()},
            "progress": 0,
            "complete": False,
            **meta,
        }
        for name, (shape, dtype) in fields.items():
            np.lib.format.open_memmap(
                path / "fields" / f"{name}.npy", "w+", _NP_DTYPE[dtype], (views, n, *shape)
            )
            if dtype == "int8":
                np.lib.format.open_memmap(
                    path / "fields" / f"{name}.scale.npy", "w+", np.float16, (views, n, *shape[:-1], 1)
                )
        if targets is not None:
            np.lib.format.open_memmap(path / "targets.npy", "w+", np.dtype(targets[1]), (n, *targets[0]))
        for name, (shape, dtype) in (extras or {}).items():
            np.lib.format.open_memmap(path / "extras" / f"{name}.npy", "w+", np.dtype(dtype), (n, *shape))
        write_json(path / "meta.json", full)
        return cls(path, full)

    @classmethod
    def open(cls, path: str | Path) -> FeatureStore:
        path = Path(path)
        if not (path / "meta.json").exists():
            raise FileNotFoundError(f"no feature store at {path} (missing meta.json)")
        return cls(path, read_json(path / "meta.json"))

    @staticmethod
    def exists(path: str | Path) -> bool:
        return (Path(path) / "meta.json").exists()

    # ------------------------------------------------------------------ properties
    @property
    def n(self) -> int:
        return int(self.meta["n"])

    @property
    def views(self) -> int:
        return int(self.meta["views"])

    @property
    def complete(self) -> bool:
        return bool(self.meta.get("complete"))

    @property
    def fields(self) -> dict[str, dict[str, Any]]:
        return self.meta["fields"]

    @property
    def extras(self) -> dict[str, dict[str, Any]]:
        return self.meta.get("extras", {})

    @property
    def task_hint(self) -> str | None:
        return self.meta.get("dataset", {}).get("meta", {}).get("task")

    @property
    def classes(self) -> list[str] | None:
        return self.meta.get("dataset", {}).get("meta", {}).get("classes")

    @property
    def backbone(self) -> dict[str, Any]:
        return self.meta.get("backbone", {})

    def field_dim(self, name: str) -> int:
        return int(self.fields[name]["shape"][-1])

    # ------------------------------------------------------------------ io
    def _memmap(self, rel: str, mode: str = "r") -> np.ndarray:
        key = f"{rel}:{mode}"
        if key not in self._mm:
            self._mm[key] = np.load(self.path / rel, mmap_mode=mode)  # type: ignore[assignment]
        return self._mm[key]

    def write(
        self,
        start: int,
        view: int,
        feats: dict[str, torch.Tensor],
        targets: np.ndarray | None = None,
        extras: dict[str, np.ndarray] | None = None,
    ) -> None:
        for name, x in feats.items():
            info = self.fields[name]
            data, scale = quantize(x, info["dtype"])
            mm = self._memmap(f"fields/{name}.npy", "r+")
            mm[view, start : start + len(data)] = data
            if scale is not None:
                self._memmap(f"fields/{name}.scale.npy", "r+")[view, start : start + len(data)] = scale
        if targets is not None and self.meta.get("targets") is not None:
            self._memmap("targets.npy", "r+")[start : start + len(targets)] = targets
        for name, arr in (extras or {}).items():
            self._memmap(f"extras/{name}.npy", "r+")[start : start + len(arr)] = arr

    def flush(self, progress: int, **meta_updates: Any) -> None:
        for mm in self._mm.values():
            if isinstance(mm, np.memmap):
                mm.flush()
        self.meta["progress"] = progress
        self.meta.update(meta_updates)
        write_json(self.path / "meta.json", self.meta)

    def raw(self, name: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Memory-mapped (V, N, ...) array and optional int8 scales, undecoded."""
        dtype = self.fields[name]["dtype"]
        data = self._memmap(f"fields/{name}.npy")
        scale = self._memmap(f"fields/{name}.scale.npy") if dtype == "int8" else None
        return data, scale

    def load(self, name: str, view: int = 0, indices: np.ndarray | None = None) -> torch.Tensor:
        """Decode a field (one view) to a float32 tensor."""
        data, scale = self.raw(name)
        d = data[view] if indices is None else data[view][indices]
        s = None if scale is None else (scale[view] if indices is None else scale[view][indices])
        return dequantize(d, self.fields[name]["dtype"], s)

    def targets(self) -> np.ndarray | None:
        if self.meta.get("targets") is None:
            return None
        return np.asarray(self._memmap("targets.npy"))

    def extra(self, name: str) -> np.ndarray:
        return np.asarray(self._memmap(f"extras/{name}.npy"))

    def keys(self) -> list[str]:
        p = self.path / "keys.txt"
        return p.read_text().splitlines() if p.exists() else [str(i) for i in range(self.n)]

    def summary(self) -> dict[str, Any]:
        from ..utils import dir_size_mb

        return {
            "path": str(self.path),
            "backbone": self.backbone.get("name"),
            "n": self.n,
            "views": self.views,
            "complete": self.complete,
            "fields": {k: f"{tuple(v['shape'])} {v['dtype']}" for k, v in self.fields.items()},
            "extras": list(self.extras),
            "task": self.task_hint,
            "size_mb": round(dir_size_mb(self.path), 2),
            "extract_seconds": self.meta.get("stats", {}).get("seconds"),
        }

    def __repr__(self) -> str:
        return f"FeatureStore({self.path}, n={self.n}, views={self.views}, fields={list(self.fields)})"


def merge_stores(paths: list[str | Path], out: str | Path) -> FeatureStore:
    """Concatenate stores (e.g. shards extracted on different machines) along samples."""
    from ..utils import stable_hash

    stores = [FeatureStore.open(p) for p in paths]
    if not stores:
        raise ValueError("nothing to merge")
    ref = stores[0]
    for st in stores:
        if not st.complete:
            raise ValueError(f"{st.path} is incomplete")
        if st.backbone != ref.backbone or st.fields != ref.fields or st.views != ref.views:
            raise ValueError(f"{st.path} was extracted with a different backbone/config than {ref.path}")
    n = sum(st.n for st in stores)
    tspec = ref.meta.get("targets")
    meta = {k: v for k, v in ref.meta.items() if k in ("backbone", "extract")}
    meta["key"] = stable_hash([st.meta.get("key") for st in stores])
    meta["dataset"] = {
        **ref.meta.get("dataset", {}),
        "fingerprint": {
            "type": "merged",
            "parts": [st.meta.get("dataset", {}).get("fingerprint") for st in stores],
        },
    }
    merged = FeatureStore.create(
        out,
        n=n,
        views=ref.views,
        fields={k: (tuple(v["shape"]), v["dtype"]) for k, v in ref.fields.items()},
        meta=meta,
        targets=None if tspec is None else (tuple(tspec["shape"]), tspec["dtype"]),
        extras={k: (tuple(v["shape"]), v["dtype"]) for k, v in ref.extras.items()},
    )
    # episode stores: keep episodes distinct and instructions consistent across the parts
    all_tasks: list[str] = []
    for st in stores:
        for t in st.meta.get("dataset", {}).get("meta", {}).get("tasks") or []:
            if str(t) not in all_tasks:
                all_tasks.append(str(t))
    if all_tasks:
        ds = merged.meta.setdefault("dataset", {})
        ds["meta"] = {**ds.get("meta", {}), "tasks": all_tasks}  # written by the final flush
    off, ep_off = 0, 0
    keys: list[str] = []
    for st in stores:
        for name in ref.fields:
            data, scale = st.raw(name)
            merged._memmap(f"fields/{name}.npy", "r+")[:, off : off + st.n] = data
            if scale is not None:
                merged._memmap(f"fields/{name}.scale.npy", "r+")[:, off : off + st.n] = scale
        if tspec is not None:
            merged._memmap("targets.npy", "r+")[off : off + st.n] = st.targets()
        for name in ref.extras:
            v = np.asarray(st.extra(name))
            if name == "episode_index":
                v = v + ep_off
            elif name == "task_index" and all_tasks:
                own = [str(t) for t in st.meta.get("dataset", {}).get("meta", {}).get("tasks") or []]
                lut = np.array([all_tasks.index(t) for t in own] or [0])
                v = lut[v.astype(np.int64)].astype(v.dtype)
            merged._memmap(f"extras/{name}.npy", "r+")[off : off + st.n] = v
        if "episode_index" in ref.extras and st.n:
            ep_off += int(np.max(st.extra("episode_index"))) + 1
        keys += st.keys()
        off += st.n
    (merged.path / "keys.txt").write_text("".join(k + "\n" for k in keys))
    secs = sum(float(st.meta.get("stats", {}).get("seconds", 0)) for st in stores)
    merged.flush(n, complete=True, stats={"seconds": secs, "merged_from": [str(st.path) for st in stores]})
    return merged
