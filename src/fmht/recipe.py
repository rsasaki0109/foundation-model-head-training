"""YAML recipes: one file describes extraction + several heads + evaluation.

.. code-block:: yaml

    name: pets-dinov2
    backbone: dinov2-s              # or a list for multi-backbone fusion
    data: folder:data/pets
    splits: {train: train, val: val, test: test}   # val/test optional
    extract: {pool: [cls, mean], views: 1, storage: float16}
    heads:
      - {head: ridge}
      - {head: logreg}
      - {head: linear, epochs: 30, sweep: {lr: [0.001, 0.003]}}
    out: runs/pets
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .bench import to_markdown
from .extract import ExtractConfig, extract
from .train import TrainConfig, train
from .utils import system_info, write_json


def load_recipe(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def run_recipe(recipe: dict[str, Any] | str | Path, progress: bool = True) -> dict[str, Any]:
    if not isinstance(recipe, dict):
        recipe = load_recipe(recipe)
    name = recipe.get("name", "recipe")
    out = Path(recipe.get("out", f"runs/{name}"))
    out.mkdir(parents=True, exist_ok=True)
    backbones = recipe["backbone"] if isinstance(recipe["backbone"], list) else [recipe["backbone"]]
    splits = recipe.get("splits", {"train": "train"})
    ecfg_kw = recipe.get("extract", {})
    data_kwargs = recipe.get("data_kwargs", {})

    from .data import SubsetSource, open_source

    stores: dict[str, list[Any]] = {k: [] for k in splits if splits[k]}
    for bname in backbones:
        from .backbones import load_backbone

        cfg = ExtractConfig(**ecfg_kw)
        bb = load_backbone(bname, image_size=cfg.image_size)
        for role, split in splits.items():
            if not split:
                continue
            src = open_source(recipe["data"], split=split, **data_kwargs)
            lim = (
                recipe.get("limit", {}).get(role)
                if isinstance(recipe.get("limit"), dict)
                else recipe.get("limit")
            )
            if lim:
                src = SubsetSource(src, n=int(lim))
            st = extract(
                bb,
                src,
                Path(recipe["store_root"]) / bname / role if recipe.get("store_root") else None,
                split=split,
                config=cfg,
                progress=progress,
            )
            stores[role].append(st)

    rows = []
    for i, hc in enumerate(recipe.get("heads", [{"head": "logreg"}])):
        hc = dict(hc)
        tag = hc.pop("name", None) or f"{i:02d}-{hc.get('head', 'linear')}"
        tc = TrainConfig(**hc, out_dir=str(out / tag))
        res = train(
            stores["train"],
            stores.get("val") or None,
            tc,
            test_stores=stores.get("test") or None,
            progress=progress,
        )
        p = res.task.primary
        row = {
            "backbone": "+".join(backbones),
            "head": tag,
            f"test_{p}": res.metrics.get(f"test_{p}", float("nan")),
            f"val_{p}": res.metrics.get(f"val_{p}"),
            "fit_s": res.timings["fit_s"],
            "head_params": res.timings["head_params"],
            "peak_rss_mb": res.timings["peak_rss_mb"],
        }
        st0 = stores["train"][0].meta.get("stats", {})
        row["images_per_sec"] = st0.get("images_per_sec")
        row["train_extract_s"] = st0.get("seconds")
        rows.append(row)
    report = {"recipe": recipe, "rows": rows, "system": system_info()}
    write_json(out / "results.json", report)
    (out / "results.md").write_text(to_markdown(rows, report["system"]))
    return report
