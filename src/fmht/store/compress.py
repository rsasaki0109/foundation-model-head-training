"""PCA compression of cached features (mostly patch tokens).

Patch tokens dominate store size: DINOv2-B on a 16x16 grid is 256 x 768 values per image.
Their channels are highly redundant, and a PCA to 64-128 dims typically keeps >90% of the
variance. Dense / attentive heads then train several times faster and the store shrinks
accordingly. The projection is saved in the store (``pca.safetensors``), copied into every
run trained on it, and applied by :class:`~fmht.predict.Predictor` at inference, so a
compressed store is a drop-in replacement.

Fit the projection on the training store, then reuse it for val/test with ``like=``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..utils import stable_hash
from .featurestore import FeatureStore, dequantize, quantize

PCA_FILE = "pca.safetensors"


def load_pca(path: str | Path) -> dict[str, torch.Tensor]:
    """``{field}.mean`` (D,) and ``{field}.components`` (k, D) tensors of a store or run dir."""
    from safetensors.torch import load_file

    p = Path(path) / PCA_FILE
    return load_file(str(p)) if p.exists() else {}


def apply_pca(x: torch.Tensor, mean: torch.Tensor, comps: torch.Tensor) -> torch.Tensor:
    return (x - mean) @ comps.T


def fit_pca(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Top-``k`` principal directions of rows of ``x``; returns (mean, components, explained)."""
    x = x.double()
    mean = x.mean(0)
    xc = x - mean
    cov = xc.T @ xc / max(1, len(x) - 1)
    evals, evecs = torch.linalg.eigh(cov)
    order = evals.argsort(descending=True)
    evals, evecs = evals[order], evecs[:, order]
    k = min(k, x.shape[1])
    explained = float(evals[:k].clamp(min=0).sum() / evals.clamp(min=0).sum().clamp(min=1e-12))
    return mean.float(), evecs[:, :k].T.contiguous().float(), explained


def compress_store(
    src: str | Path | FeatureStore,
    out: str | Path,
    dims: dict[str, int] | None = None,
    like: str | Path | FeatureStore | None = None,
    fit_rows: int = 200_000,
    chunk: int = 1024,
    seed: int = 0,
) -> FeatureStore:
    """Write a copy of ``src`` whose fields in ``dims`` are PCA-projected to ``dims[field]``.

    ``like``: a store compressed earlier (e.g. the training split) whose projection is reused,
    which is what val / test splits need. Other fields, targets, extras and keys are copied.
    """
    from safetensors.torch import save_file

    st = src if isinstance(src, FeatureStore) else FeatureStore.open(src)
    if not st.complete:
        raise ValueError(f"{st.path} is incomplete")
    if like is not None:
        ref = like if isinstance(like, FeatureStore) else FeatureStore.open(like)
        pca = load_pca(ref.path)
        if not pca:
            raise ValueError(f"{ref.path} has no PCA projection")
        info = dict(ref.meta.get("pca", {}))
    else:
        if not dims:
            raise ValueError("give dims={field: k} or like=<compressed store>")
        pca, info = {}, {}
        rng = np.random.default_rng(seed)
        for name, k in dims.items():
            if name not in st.fields:
                raise KeyError(f"field {name!r} not in store (have {list(st.fields)})")
            d = st.fields[name]["shape"][-1]
            per = int(np.prod(st.fields[name]["shape"][:-1]))  # tokens per sample
            nsamp = min(st.n, max(1, fit_rows // per))
            idx = np.sort(rng.choice(st.n, nsamp, replace=False))
            x = st.load(name, 0, idx).reshape(-1, d)
            mean, comps, expl = fit_pca(x, k)
            pca[f"{name}.mean"], pca[f"{name}.components"] = mean, comps
            info[name] = {"dim": int(comps.shape[0]), "from_dim": d, "explained": round(expl, 5)}
    names = sorted(info)
    for name in names:
        if name not in st.fields:
            raise KeyError(f"field {name!r} of the projection not in {st.path}")
        if st.fields[name]["shape"][-1] != pca[f"{name}.mean"].shape[0]:
            raise ValueError(f"field {name!r} has a different dimension than the projection")

    fields = {}
    for k, v in st.fields.items():
        shape = list(v["shape"])
        if k in info:
            shape[-1] = info[k]["dim"]
        fields[k] = (tuple(shape), v["dtype"])
    tspec = st.meta.get("targets")
    meta = {k: v for k, v in st.meta.items() if k in ("backbone", "extract", "dataset")}
    meta["key"] = stable_hash([st.meta.get("key"), {k: info[k]["dim"] for k in names},
                               stable_hash({k: v.tolist() for k, v in sorted(pca.items())})])
    meta["pca"] = info
    out_st = FeatureStore.create(
        out,
        n=st.n,
        views=st.views,
        fields=fields,
        meta=meta,
        targets=None if tspec is None else (tuple(tspec["shape"]), tspec["dtype"]),
        extras={k: (tuple(v["shape"]), v["dtype"]) for k, v in st.extras.items()},
    )
    for name, info_f in st.fields.items():
        data, scale = st.raw(name)
        dst = out_st._memmap(f"fields/{name}.npy", "r+")
        if name not in info:
            dst[:] = data
            if scale is not None:
                out_st._memmap(f"fields/{name}.scale.npy", "r+")[:] = scale
            continue
        mean, comps = pca[f"{name}.mean"], pca[f"{name}.components"]
        for v in range(st.views):
            for s in range(0, st.n, chunk):
                e = min(st.n, s + chunk)
                x = dequantize(data[v, s:e], info_f["dtype"], None if scale is None else scale[v, s:e])
                q, sc = quantize(apply_pca(x.float(), mean, comps), info_f["dtype"])
                dst[v, s:e] = q
                if sc is not None:
                    out_st._memmap(f"fields/{name}.scale.npy", "r+")[v, s:e] = sc
    if tspec is not None:
        out_st._memmap("targets.npy", "r+")[:] = st.targets()
    for name in st.extras:
        out_st._memmap(f"extras/{name}.npy", "r+")[:] = st.extra(name)
    (out_st.path / "keys.txt").write_text("".join(k + "\n" for k in st.keys()))
    save_file({k: v.contiguous() for k, v in pca.items()}, str(out_st.path / PCA_FILE))
    out_st.flush(st.n, complete=True, stats={**st.meta.get("stats", {}), "compressed_from": str(st.path)})
    return out_st
