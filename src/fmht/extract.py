"""Feature extraction: run the frozen backbone once and write a :class:`FeatureStore`.

The output directory is content-addressed by (backbone spec, extraction config, dataset
fingerprint): re-running the same command is a cache hit, a changed config never silently
reuses stale features, and an interrupted run resumes where it stopped -- important when
a cheap CPU box chews through a dataset for days.
"""

from __future__ import annotations

import contextlib
import logging
import re
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .backbones import Backbone, Preprocessor, load_backbone, pool_tokens
from .data import Source, augment_image, open_source
from .store import FeatureStore
from .utils import cache_root, configure_threads, peak_rss_mb, resolve_device, stable_hash

log = logging.getLogger("fmht")


@dataclass
class ExtractConfig:
    pool: list[str] = field(default_factory=lambda: ["cls", "mean"])
    layers: list[int] = field(default_factory=lambda: [-1])
    patch_grid: int | None = None  # pool patch tokens to g x g (None = native grid)
    views: int = 1  # 1 clean view + (views-1) augmented views
    augment: str = "standard"  # preset for augmented views: light | standard | strong
    storage: str = "float16"  # float32 | float16 | bfloat16 | int8
    batch_size: int = 32
    num_workers: int = 2
    device: str = "auto"
    precision: str = "auto"  # auto | fp32 | bf16 | fp16
    quantize: str | None = None  # "int8": dynamic int8 Linear layers (CPU, experimental)
    compile: bool = False
    num_threads: int | None = None
    image_size: int | None = None  # override backbone resolution (big speed knob on CPU)
    center_crop: bool = True  # False: keep the full central square (auto for segmentation)
    flush_every: int = 20
    seed: int = 0

    def cache_relevant(self) -> dict[str, Any]:
        """Only settings that change feature *values* enter the cache key."""
        d = asdict(self)
        keep = ["pool", "layers", "patch_grid", "views", "augment", "storage", "seed", "quantize"]
        out = {k: d[k] for k in keep}
        if self.views <= 1:
            out.pop("augment")
            out.pop("seed")
        out["low_precision"] = self.precision in ("bf16", "fp16")
        return out


class _ExtractDataset(Dataset):
    def __init__(self, source: Source, pre: Preprocessor, views: int, augment: str, seed: int, offset: int):
        self.source, self.pre, self.views, self.augment, self.seed, self.offset = (
            source,
            pre,
            views,
            augment,
            seed,
            offset,
        )

    def __len__(self) -> int:
        return len(self.source) - self.offset

    def __getitem__(self, j: int) -> dict[str, Any]:
        i = j + self.offset
        s = self.source[i]
        px = [self.pre.one(s.image)]
        for v in range(1, self.views):
            if isinstance(s.image, (list, tuple)):
                aug: Any = [augment_image(f, self.augment, hash((self.seed, i, v)) % 2**31) for f in s.image]
            else:
                aug = augment_image(s.image, self.augment, hash((self.seed, i, v)) % 2**31)
            px.append(self.pre.one(aug))
        return {"pixels": torch.stack(px), "target": s.target, "extras": s.extras, "key": s.key}


def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pixels": torch.stack([b["pixels"] for b in batch]),
        "key": [b["key"] for b in batch],
    }
    tg = [b["target"] for b in batch]
    out["target"] = None if tg[0] is None else np.stack([np.asarray(t) for t in tg])
    out["extras"] = {k: np.stack([np.asarray(b["extras"][k]) for b in batch]) for k in batch[0]["extras"]}
    return out


def _worker_init(_: int) -> None:
    torch.set_num_threads(1)


def _autocast(device: torch.device, precision: str):
    if precision == "auto":
        precision = "fp16" if device.type == "cuda" else "fp32"
    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device.type, dtype=dtype)


def default_store_path(backbone_name: str, split: str, key: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.+-]+", "_", backbone_name)
    return cache_root() / "features" / safe / f"{split}-{key}"


def prepare_backbone(backbone: str | Backbone, cfg: ExtractConfig) -> Backbone:
    if isinstance(backbone, str):
        backbone = load_backbone(backbone, image_size=cfg.image_size)
    return backbone


def extract(
    backbone: str | Backbone,
    source: str | Source,
    out: str | Path | None = None,
    *,
    split: str = "train",
    config: ExtractConfig | None = None,
    resume: bool = True,
    overwrite: bool = False,
    progress: bool = True,
    **overrides: Any,
) -> FeatureStore:
    """Extract features of ``source`` with ``backbone`` into a feature store and return it.

    ``overrides`` are applied to ``config`` (e.g. ``pool=["cls","patch"], views=4``).
    """
    cfg = config or ExtractConfig()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise TypeError(f"unknown extract option {k!r}")
        setattr(cfg, k, v)
    threads = configure_threads(cfg.num_threads)
    src = open_source(source, split=split) if isinstance(source, str) else source
    bb = prepare_backbone(backbone, cfg)
    if not cfg.center_crop or src.meta.get("task") == "segmentation":
        bb.spec.resize_size = None  # masks are cropped to the central square; images must match
    spec = bb.spec
    fp = src.fingerprint()
    key = stable_hash({"backbone": spec.to_dict(), "extract": cfg.cache_relevant(), "data": fp})
    path = Path(out) if out else default_store_path(spec.name, split, key)

    if FeatureStore.exists(path) and not overwrite:
        st = FeatureStore.open(path)
        if st.meta.get("key") != key:
            raise FileExistsError(
                f"{path} holds features for a different config (key {st.meta.get('key')} != {key}); use overwrite=True"
            )
        if st.complete:
            log.info("cache hit: %s", path)
            return st
        if not resume:
            raise FileExistsError(f"{path} is a partial store; pass resume=True or overwrite=True")
    else:
        st = None
    if overwrite and path.exists():
        import shutil

        shutil.rmtree(path)
        st = None

    device = resolve_device(cfg.device)
    if cfg.quantize == "int8":
        if device.type != "cpu":
            raise ValueError("dynamic int8 quantisation is CPU-only")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from torch.ao.quantization import quantize_dynamic

            bb = quantize_dynamic(bb, {torch.nn.Linear}, dtype=torch.qint8)
    bb = bb.to(device)
    fwd = bb.forward_tokens
    if cfg.compile:
        fwd = torch.compile(bb.forward_tokens, dynamic=True)
    last_layer = bb.normalize_layers([-1])[0]
    pre = Preprocessor(spec)
    n = len(src)
    if n == 0:
        raise ValueError("data source is empty")

    def run(px: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.inference_mode(), _autocast(device, cfg.precision):
            tok = fwd(px.to(device, non_blocking=True), cfg.layers)
            return {k: v.float() for k, v in pool_tokens(tok, cfg.pool, last_layer, cfg.patch_grid).items()}

    if st is None:
        first = _ExtractDataset(src, pre, 1, cfg.augment, cfg.seed, 0)[0]
        probe = run(first["pixels"][:1])
        fields = {k: (tuple(v.shape[1:]), cfg.storage) for k, v in probe.items()}
        t = first["target"]
        if t is None:
            tspec = None
        else:
            ta = np.asarray(t)
            tspec = (tuple(ta.shape), "int64" if np.issubdtype(ta.dtype, np.integer) else "float32")
        extras = {
            k: (tuple(np.asarray(v).shape), str(np.asarray(v).dtype)) for k, v in first["extras"].items()
        }
        meta = {
            "key": key,
            "backbone": spec.to_dict(),
            "extract": asdict(cfg),
            "dataset": {"fingerprint": fp, "meta": src.meta, "split": split},
        }
        st = FeatureStore.create(
            path, n=n, views=cfg.views, fields=fields, meta=meta, targets=tspec, extras=extras
        )
        (path / "keys.txt").write_text("")
    start = int(st.meta.get("progress", 0))
    if start:
        log.info("resuming %s at %d/%d", path, start, n)
        keys = (path / "keys.txt").read_text().splitlines()[:start]
        (path / "keys.txt").write_text("".join(k + "\n" for k in keys))

    ds = _ExtractDataset(src, pre, cfg.views, cfg.augment, cfg.seed, start)
    workers = cfg.num_workers if len(ds) > cfg.batch_size else 0
    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        num_workers=workers,
        collate_fn=_collate,
        worker_init_fn=_worker_init if workers else None,
        pin_memory=device.type == "cuda",
        prefetch_factor=4 if workers else None,
    )
    t0 = time.perf_counter()
    prev_seconds = float(st.meta.get("stats", {}).get("seconds", 0.0))
    done = start
    bar = None
    if progress:
        try:
            from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

            bar = Progress(
                TextColumn("[bold]extract[/] " + spec.name),
                BarColumn(),
                MofNCompleteColumn(),
                TimeRemainingColumn(),
                transient=False,
            )
            bar.start()
            task = bar.add_task("x", total=n, completed=start)
        except Exception:  # pragma: no cover
            bar = None
    try:
        with open(path / "keys.txt", "a") as keyf:
            for bi, batch in enumerate(dl):
                px = batch["pixels"]
                b = px.shape[0]
                for v in range(cfg.views):
                    feats = run(px[:, v])
                    st.write(
                        done,
                        v,
                        feats,
                        batch["target"] if v == 0 else None,
                        batch["extras"] if v == 0 else None,
                    )
                keyf.write("".join(k + "\n" for k in batch["key"]))
                done += b
                if bar is not None:
                    bar.update(task, completed=done)
                if (bi + 1) % cfg.flush_every == 0:
                    keyf.flush()
                    st.flush(done, stats={"seconds": prev_seconds + time.perf_counter() - t0})
    finally:
        if bar is not None:
            bar.stop()
        secs = prev_seconds + time.perf_counter() - t0
        st.flush(
            done,
            complete=done >= n,
            stats={
                "seconds": round(secs, 3),
                "images_per_sec": round((done - start) * cfg.views / max(time.perf_counter() - t0, 1e-9), 2),
                "device": str(device),
                "threads": threads,
                "peak_rss_mb": round(peak_rss_mb(), 1),
            },
        )
    return st


def extract_splits(
    backbone: str | Backbone,
    data: str,
    splits: tuple[str, ...] = ("train", "val"),
    out_root: str | Path | None = None,
    config: ExtractConfig | None = None,
    **kw: Any,
) -> dict[str, FeatureStore]:
    """Extract several splits with one loaded backbone."""
    cfg = config or ExtractConfig()
    bb = prepare_backbone(backbone, cfg)
    stores = {}
    for sp in splits:
        out = Path(out_root) / sp if out_root else None
        stores[sp] = extract(bb, data, out, split=sp, config=cfg, **kw)
    return stores
