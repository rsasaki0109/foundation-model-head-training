"""Benchmarks: accuracy x time x memory x money, and extraction-time estimates.

``benchmark`` runs a (backbones x heads) matrix on one dataset and reports, per cell:
extraction throughput / time / store size, head fit time, peak RSS, head parameters, the
primary validation/test metric and the dollar cost at a given instance price.
``estimate`` answers "how long will my CPU box take to featurise N images?" before you
commit to a multi-day run.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from ..backbones import load_backbone
from ..data import SubsetSource, open_source
from ..extract import ExtractConfig, extract
from ..train import TrainConfig, train
from ..utils import configure_threads, dir_size_mb, peak_rss_mb, system_info, write_json

DEFAULT_HEAD_CFGS: dict[str, dict[str, Any]] = {
    "ncm": {},
    "knn": {},
    "ridge": {},
    "logreg": {},
    "linear": {"epochs": 30, "sweep": {"lr": [1e-3, 3e-3, 1e-2]}},
    "mlp": {"epochs": 30, "sweep": {"lr": [1e-3, 3e-3]}},
    "ep": {"epochs": 30, "lr": 3e-3},
    "attentive": {"epochs": 30, "lr": 1e-3},
}


def estimate(
    backbone: str,
    images: int,
    views: int = 1,
    batch_size: int = 32,
    image_size: int | None = None,
    precision: str = "fp32",
    device: str = "cpu",
    num_threads: int | None = None,
    price_per_hour: float = 0.0,
    seconds: float = 8.0,
) -> dict[str, Any]:
    """Measure backbone throughput on random pixels and extrapolate to ``images`` x ``views``."""
    from ..extract import _autocast

    threads = configure_threads(num_threads)
    bb = load_backbone(backbone, image_size=image_size).to(device)
    s = bb.spec
    shape = (
        (batch_size, s.num_frames, 3, s.image_size, s.image_size)
        if s.modality == "video"
        else (batch_size, 3, s.image_size, s.image_size)
    )
    x = torch.randn(shape, device=device)
    dev = torch.device(device)
    with torch.inference_mode(), _autocast(dev, precision):
        bb.forward_tokens(x[:2], [-1])  # warm-up
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds or n == 0:
            bb.forward_tokens(x, [-1])
            n += batch_size
        dt = time.perf_counter() - t0
    ips = n / dt
    total_h = images * views / ips / 3600
    return {
        "backbone": backbone,
        "image_size": s.image_size,
        "threads": threads,
        "precision": precision,
        "images_per_sec": round(ips, 2),
        "hours": round(total_h, 3),
        "days": round(total_h / 24, 3),
        "cost_usd": round(total_h * price_per_hour, 2) if price_per_hour else None,
        "params_m": round(sum(p.numel() for p in bb.parameters()) / 1e6, 1),
    }


def benchmark(
    backbones: list[str],
    data: str,
    heads: list[str],
    *,
    train_split: str = "train",
    test_split: str = "test",
    limit_train: int | None = None,
    limit_test: int | None = None,
    extract_cfg: ExtractConfig | None = None,
    head_cfgs: dict[str, dict[str, Any]] | None = None,
    out_dir: str | Path = "runs/bench",
    price_per_hour: float = 0.0,
    store_root: str | Path | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    head_cfgs = {**DEFAULT_HEAD_CFGS, **(head_cfgs or {})}
    tr_src = open_source(data, split=train_split)
    te_src = open_source(data, split=test_split)
    if limit_train:
        tr_src = SubsetSource(tr_src, n=limit_train)
    if limit_test:
        te_src = SubsetSource(te_src, n=limit_test)
    rows: list[dict[str, Any]] = []
    for name in backbones:
        cfg = extract_cfg or ExtractConfig()
        needs_patch = any(h in ("ep", "attentive", "dense") for h in heads)
        if needs_patch and "patch" not in cfg.pool:
            cfg.pool = [*cfg.pool, "patch"]
            cfg.patch_grid = cfg.patch_grid or 8
        bb = load_backbone(name, image_size=cfg.image_size)
        params_m = sum(p.numel() for p in bb.parameters()) / 1e6
        stores = {}
        ext: dict[str, Any] = {}
        for split, src in (("train", tr_src), ("test", te_src)):
            out = Path(store_root) / name / split if store_root else None
            st = extract(bb, src, out, split=split, config=cfg, progress=progress)
            stores[split] = st
            stt = st.meta.get("stats", {})
            ext[f"{split}_extract_s"] = stt.get("seconds")
            ext[f"{split}_store_mb"] = round(dir_size_mb(st.path), 2)
            ext["images_per_sec"] = stt.get("images_per_sec")
        del bb
        gc.collect()
        for h in heads:
            hc = dict(head_cfgs.get(h, {}))
            tc = TrainConfig(head=h, **{k: v for k, v in hc.items() if k in TrainConfig.__dataclass_fields__})
            res = train(stores["train"], None, tc, test_stores=stores["test"], progress=progress)
            primary = res.task.primary
            fit_s = res.timings["fit_s"]
            total_extract = (ext.get("train_extract_s") or 0) + (ext.get("test_extract_s") or 0)
            row = {
                "backbone": name,
                "backbone_params_m": round(params_m, 1),
                "head": h,
                f"test_{primary}": round(res.metrics.get(f"test_{primary}", float("nan")), 4),
                f"val_{primary}": round(res.metrics.get(f"val_{primary}", float("nan")), 4),
                "fit_s": fit_s,
                "head_params": res.timings["head_params"],
                "peak_rss_mb": res.timings["peak_rss_mb"],
                **ext,
                "n_train": len(tr_src),
                "n_test": len(te_src),
            }
            if price_per_hour:
                row["cost_usd_extract"] = round(total_extract / 3600 * price_per_hour, 4)
                row["cost_usd_fit"] = round(fit_s / 3600 * price_per_hour, 5)
            rows.append(row)
    report = {"system": system_info(), "data": data, "rows": rows, "peak_rss_mb": round(peak_rss_mb(), 1)}
    write_json(out_dir / "results.json", report)
    (out_dir / "results.md").write_text(to_markdown(rows, report["system"]))
    return report


def to_markdown(rows: list[dict[str, Any]], system: dict[str, Any] | None = None) -> str:
    if not rows:
        return "(no results)\n"
    metric = next(k for k in rows[0] if k.startswith("test_"))
    cols = [
        "backbone",
        "head",
        metric,
        "fit_s",
        "head_params",
        "images_per_sec",
        "train_extract_s",
        "train_store_mb",
        "peak_rss_mb",
    ]
    if "cost_usd_extract" in rows[0]:
        cols += ["cost_usd_extract"]
    lines = []
    if system:
        lines.append(
            f"System: {system.get('processor')} | {system.get('logical_cpus')} CPUs | {system.get('ram_gb')} GB RAM | torch {system.get('torch')}\n"
        )
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            vals.append(f"{v:.4f}" if isinstance(v, float) and c == metric else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def summarize(path: str | Path) -> str:
    rep = json.loads(Path(path).read_text())
    return to_markdown(rep["rows"], rep.get("system"))


__all__ = ["benchmark", "estimate", "to_markdown", "summarize", "DEFAULT_HEAD_CFGS"]
