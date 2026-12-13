"""Head training on cached features.

Design points for cheap CPUs:

* batches are gathered from RAM-resident (or memory-mapped) storage-dtype arrays,
  no DataLoader workers, no per-sample Python;
* **parallel sweeps**: every hyper-parameter combination of ``sweep`` is trained in the
  same pass over the data (each batch is fetched/decoded/augmented once and fed to all
  heads), and the best one on validation is kept -- the DINOv2 linear-eval trick, made
  generic;
* closed-form / full-batch solvers (ridge, logreg, ncm, knn) for second-scale baselines;
* augmented views cached at extraction + free feature-space augmentation at train time.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..data.augment import FeatureAugment
from ..heads import HEADS, SOLVERS, Head, head_class, is_solver
from ..store import FeatureStore
from ..tasks import Task, make_task
from ..utils import Timer, configure_threads, peak_rss_mb, write_json
from .data import FeatureData

log = logging.getLogger("fmht")

NON_INPUT_EXTRAS = ("episode_index", "frame_index", "action_pad")


@dataclass
class TrainConfig:
    head: str = "linear"
    head_kwargs: dict[str, Any] = field(default_factory=dict)
    task: str | None = None  # default: inferred from the store
    task_kwargs: dict[str, Any] = field(default_factory=dict)
    inputs: list[str] | None = None  # default: chosen from the head type and available fields
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    optimizer: str = "adamw"  # adamw | sgd
    label_smoothing: float = 0.0
    sweep: dict[str, list[Any]] = field(
        default_factory=dict
    )  # e.g. {"lr": [1e-3, 3e-3], "weight_decay": [0, 1e-4]}
    use_views: bool = True  # sample a random cached augmented view each epoch
    feature_aug: dict[str, float] = field(default_factory=dict)  # FeatureAugment kwargs
    val_fraction: float = 0.1  # used only when no validation store is given
    eval_every: int = 1
    patience: int = 0  # early stopping (epochs without improvement); 0 = off
    history: int = 0  # policy: stack features of the previous k frames
    in_memory: bool | str = "auto"
    num_threads: int | None = None
    seed: int = 0
    out_dir: str | None = None
    text_init: list[str] | None = None  # zero-shot init prompts (VLM backbones, linear head on `pooled`)

    def flat(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainResult:
    run_dir: Path | None
    head: Head
    task: Task
    config: TrainConfig
    metrics: dict[str, float]
    sweep: list[dict[str, Any]]
    history: list[dict[str, Any]]
    timings: dict[str, float]
    inputs: list[str]
    feature_spec: dict[str, Any]
    pca: dict[str, torch.Tensor] = field(default_factory=dict)  # projections of compressed stores

    def summary(self) -> dict[str, Any]:
        return {
            "head": self.config.head,
            "task": self.task.name,
            "metrics": self.metrics,
            "timings": self.timings,
            "run_dir": str(self.run_dir) if self.run_dir else None,
        }


# ---------------------------------------------------------------------- helpers


def _as_stores(x: Any) -> list[FeatureStore]:
    if x is None:
        return []
    if isinstance(x, (str, Path)):
        return [FeatureStore.open(x)]
    if isinstance(x, FeatureStore):
        return [x]
    return [FeatureStore.open(s) if isinstance(s, (str, Path)) else s for s in x]


def default_inputs(stores: list[FeatureStore], head: str, task: str) -> list[str]:
    patch_head = head in ("attentive", "ep", "dense")
    names: list[str] = []
    for i, st in enumerate(stores):
        pre = "" if i == 0 else f"s{i}."
        fields = st.fields
        if patch_head:
            cands = [f for f in fields if f == "patch"] or [f for f in fields if len(fields[f]["shape"]) == 2]
            if not cands:
                raise ValueError(
                    f"head {head!r} needs patch tokens: extract with --pool patch (store has {list(fields)})"
                )
            if i == 0:
                names.append(cands[0])
            continue
        if head == "layerfuse":
            names += [pre + f for f in fields if f.startswith("cls")] or [
                pre + f for f in fields if len(fields[f]["shape"]) == 1
            ]
            continue
        one_d = [f for f in fields if len(fields[f]["shape"]) == 1]
        vec = (
            [f for f in ("cls", "mean", "pooled") if f in fields]
            or [f for f in one_d if "@" not in f]
            or one_d
        )
        if not vec and i == 0:
            raise ValueError(f"no vector features in store; fields={list(fields)}")
        names += [pre + f for f in vec]
    if task == "policy" and "state" in stores[0].extras:
        names.append("state")
    if task == "policy" and len(store_tasks(stores[0]) or []) > 1:
        names.append("task_onehot")  # language-conditioned: several instructions in the data
    return names


def store_tasks(store: FeatureStore) -> list[str] | None:
    """Language instructions of an episode store (``meta.tasks``), if it has a task_index."""
    if "task_index" not in store.extras:
        return None
    tasks = store.meta.get("dataset", {}).get("meta", {}).get("tasks")
    if tasks:
        return [str(t) for t in tasks]
    n = int(store.extra("task_index").max()) + 1 if store.n else 1
    return [str(i) for i in range(n)]


def split_indices(store: FeatureStore, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random split; grouped by episode for robot data to avoid train/val leakage."""
    rng = np.random.default_rng(seed)
    n = store.n
    if "episode_index" in store.extras:
        ep = store.extra("episode_index")
        uniq = np.unique(ep)
        rng.shuffle(uniq)
        nval = max(1, int(round(len(uniq) * frac)))
        val_eps = set(uniq[:nval].tolist())
        mask = np.array([e in val_eps for e in ep])
        return np.where(~mask)[0], np.where(mask)[0]
    perm = rng.permutation(n)
    nval = max(1, int(round(n * frac)))
    return np.sort(perm[nval:]), np.sort(perm[:nval])


def _scheduler(opt: torch.optim.Optimizer, total: int, warmup: int) -> torch.optim.lr_scheduler.LambdaLR:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _predict(
    head: Head, data: FeatureData, batch_size: int = 2048
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    head.eval()
    outs, extras = [], {}
    with torch.inference_mode():
        for s in range(0, len(data), batch_size):
            pos = np.arange(s, min(len(data), s + batch_size))
            b = data.get(pos)
            outs.append(head(b))
            for e in NON_INPUT_EXTRAS:
                if e in b:
                    extras.setdefault(e, []).append(b[e])
    return torch.cat(outs), {k: torch.cat(v) for k, v in extras.items()}


def generative_val_loss(
    head: Head, task: Task, data: FeatureData, y: torch.Tensor, seed: int = 0, batch_size: int = 2048
) -> float:
    """Validation objective of generative heads (e.g. flow matching), with fixed noise."""
    head.eval()
    total, count = 0.0, 0
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(seed)
        for s in range(0, len(data), batch_size):
            pos = np.arange(s, min(len(data), s + batch_size))
            total += head.training_loss(data.get(pos), y[torch.from_numpy(pos)], task).item() * len(pos)
            count += len(pos)
    return total / max(1, count)


def evaluate_head(head: Head, task: Task, data: FeatureData) -> dict[str, float]:
    pred, extras = _predict(head, data)
    y = task.encode_targets(data.targets())
    return task.metrics(pred.float(), y, extras)


def _text_init(head: Head, task: Task, prompts: list[str], backbone_name: str, inputs: list[str]) -> None:
    """Initialise a linear head from text embeddings (CLIP/SigLIP zero-shot classifier)."""
    from ..backbones import load_backbone

    if inputs != ["pooled"]:
        raise ValueError("text_init requires inputs=['pooled'] from a VLM backbone")
    bb = load_backbone(backbone_name)
    classes = task.cfg["classes"]
    texts = [p.format(c.replace("_", " ")) for c in classes for p in prompts]
    emb = bb.encode_text(texts).view(len(classes), len(prompts), -1).mean(1)
    emb = torch.nn.functional.normalize(emb, dim=-1)
    # the head standardises inputs: x_n = (x - mu)/sd  =>  x . e = x_n . (e*sd) + mu . e
    sd, mu = head.sd0, head.mu0
    with torch.no_grad():
        scale = 10.0
        head.fc.weight.copy_(emb * sd * scale)
        head.fc.bias.copy_((emb @ mu) * scale)


# ---------------------------------------------------------------------- main entry


def train(
    train_stores: Any,
    val_stores: Any = None,
    config: TrainConfig | None = None,
    test_stores: Any = None,
    progress: bool = True,
    **overrides: Any,
) -> TrainResult:
    """Train a head on cached features.

    ``train_stores`` / ``val_stores`` may be a path, a :class:`FeatureStore`, or a list of
    them (multi-backbone fusion). Without a validation store, ``val_fraction`` of the
    training set is held out (by episode for robot data).
    """
    cfg = copy.deepcopy(config) if config else TrainConfig()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise TypeError(f"unknown train option {k!r}")
        setattr(cfg, k, v)
    threads = configure_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    tr_stores = _as_stores(train_stores)
    va_stores = _as_stores(val_stores)
    te_stores = _as_stores(test_stores)
    base = tr_stores[0]
    task = make_task(cfg.task, base.task_hint, **cfg.task_kwargs)
    if cfg.label_smoothing and task.name == "classification":
        task.cfg["label_smoothing"] = cfg.label_smoothing

    inputs = cfg.inputs or default_inputs(tr_stores, cfg.head, task.name)
    if cfg.history:
        if task.name != "policy":
            raise ValueError("history is only supported for the policy task")
    feat_fields = [n for n in inputs if n not in base.extras and "~h" not in n and n != "task_onehot"]
    extra_fields = [n for n in inputs if n in base.extras] + [e for e in NON_INPUT_EXTRAS if e in base.extras]
    tasks = None
    if "task_onehot" in inputs:
        tasks = store_tasks(base)
        if tasks is None:
            raise ValueError("input 'task_onehot' needs a store with a task_index extra (episodes with instructions)")
        extra_fields.append("task_index")
        task.cfg["instructions"] = tasks
    if cfg.history:
        inputs = inputs + [f"{f}~h{cfg.history}" for f in feat_fields if len(base.fields[f]["shape"]) == 1]

    with Timer() as t_load:
        if va_stores:
            tr_idx, va_idx = None, None
            train_data = FeatureData(tr_stores, feat_fields, None, cfg.in_memory, extra_fields, cfg.history, tasks)
            val_data = FeatureData(va_stores, feat_fields, None, cfg.in_memory, extra_fields, cfg.history, tasks)
        else:
            tr_idx, va_idx = split_indices(base, cfg.val_fraction, cfg.seed)
            train_data = FeatureData(tr_stores, feat_fields, tr_idx, cfg.in_memory, extra_fields, cfg.history, tasks)
            val_data = FeatureData(tr_stores, feat_fields, va_idx, cfg.in_memory, extra_fields, cfg.history, tasks)
    timings["load_s"] = round(t_load.elapsed, 3)

    y_train_np = train_data.targets()
    task.fit(y_train_np, base.meta.get("dataset", {}).get("meta", {}))
    shapes = train_data.shapes
    missing = [n for n in inputs if n not in shapes]
    if missing:
        raise ValueError(f"inputs {missing} not available; have {sorted(shapes)}")
    in_shapes = {n: shapes[n] for n in inputs}
    stats = train_data.stats(inputs)
    y_train = task.encode_targets(y_train_np)
    y_val = task.encode_targets(val_data.targets())
    feature_spec = {
        "backbone": base.backbone,
        "extract": {
            k: base.meta.get("extract", {}).get(k) for k in ("pool", "layers", "patch_grid", "image_size")
        },
        "fused": [s.backbone for s in tr_stores[1:]],
        "fused_extract": [
            {k: s.meta.get("extract", {}).get(k) for k in ("pool", "layers", "patch_grid")}
            for s in tr_stores[1:]
        ],
    }

    from ..store.compress import load_pca

    pca: dict[str, torch.Tensor] = {}
    for i, st in enumerate(tr_stores):
        pre = "" if i == 0 else f"s{i}."
        pca.update({pre + k: v for k, v in load_pca(st.path).items()})
    if pca:
        feature_spec["pca"] = sorted({k.rsplit(".", 1)[0] for k in pca})

    sweep_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    with Timer() as t_fit:
        if is_solver(cfg.head):
            cls, fit = SOLVERS[cfg.head]
            kw = dict(cfg.head_kwargs)
            if cfg.head == "knn":
                kw["task_name"] = task.name
            head = cls(in_shapes, task.out_dim, stats, **kw)
            nviews = train_data.views if cfg.use_views else 1
            tr_all = train_data.all(nviews)
            reps = len(next(iter(tr_all.values()))) // len(train_data)
            ytr = torch.cat([y_train] * reps)
            head, info = fit(head, task, tr_all, ytr, val_data.all(), y_val, **cfg.head_kwargs)
            sweep_rows.append({k: v for k, v in info.items() if k != "path"})
            history = info.get("path", [])
        else:
            head, sweep_rows, history = _train_sgd(
                cfg, task, in_shapes, stats, train_data, val_data, y_train, y_val, rng, progress
            )
    timings["fit_s"] = round(t_fit.elapsed, 3)

    with Timer() as t_eval:
        metrics = {f"val_{k}": v for k, v in evaluate_head(head, task, val_data).items()}
        for i, te in enumerate(te_stores):
            test_data = FeatureData(
                [te] + _as_stores(None), feat_fields, None, cfg.in_memory, extra_fields, cfg.history, tasks
            )
            for k, v in evaluate_head(head, task, test_data).items():
                metrics[f"test_{k}" if i == 0 else f"test{i}_{k}"] = v
    timings["eval_s"] = round(t_eval.elapsed, 3)
    timings["total_s"] = round(time.perf_counter() - t_all, 3)
    timings["peak_rss_mb"] = round(peak_rss_mb(), 1)
    timings["threads"] = threads
    timings["train_samples"] = len(train_data)
    timings["head_params"] = sum(p.numel() for p in head.parameters())

    result = TrainResult(None, head, task, cfg, metrics, sweep_rows, history, timings, inputs, feature_spec, pca)
    if cfg.out_dir:
        result.run_dir = save_run(result, cfg.out_dir)
    return result


def _train_sgd(cfg, task, in_shapes, stats, train_data, val_data, y_train, y_val, rng, progress):
    cls = head_class(cfg.head)
    keys = list(cfg.sweep)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[cfg.sweep[k] for k in keys])] or [{}]
    n = len(train_data)
    bs = min(cfg.batch_size, n)
    steps_per_epoch = max(1, n // bs)
    total = steps_per_epoch * cfg.epochs
    runs = []
    for combo in combos:
        hp = {"lr": cfg.lr, "weight_decay": cfg.weight_decay, **combo}
        head_kw = {**cfg.head_kwargs, **{k: v for k, v in combo.items() if k not in ("lr", "weight_decay")}}
        torch.manual_seed(cfg.seed)
        head = cls(in_shapes, task.out_dim, stats, **head_kw)
        if cfg.text_init:
            _text_init(head, task, cfg.text_init, train_data.stores[0].backbone.get("name"), list(in_shapes))
        decay = [p for nme, p in head.named_parameters() if p.dim() > 1 and "query" not in nme]
        no_decay = [p for nme, p in head.named_parameters() if not (p.dim() > 1 and "query" not in nme)]
        groups = [
            {"params": decay, "weight_decay": hp["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        if cfg.optimizer == "sgd":
            opt = torch.optim.SGD(groups, lr=hp["lr"], momentum=0.9)
        else:
            opt = torch.optim.AdamW(groups, lr=hp["lr"])
        sched = _scheduler(opt, total, int(cfg.warmup_epochs * steps_per_epoch))
        runs.append(
            {
                "combo": combo,
                "hp": hp,
                "head": head,
                "opt": opt,
                "sched": sched,
                "best": None,
                "best_state": None,
                "bad": 0,
                "stopped": False,
                "best_epoch": 0,
            }
        )

    generative = hasattr(runs[0]["head"], "training_loss")

    def better(a: float, b: float) -> bool:
        return a < b if generative else task.better(a, b)

    aug = FeatureAugment(**cfg.feature_aug)
    use_views = cfg.use_views and train_data.views > 1
    mixup = aug.mixup if task.name == "classification" else 0.0
    history = []
    bar = None
    if progress:
        try:
            from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

            bar = Progress(
                TextColumn(f"[bold]train[/] {cfg.head} x{len(runs)}"),
                BarColumn(),
                TextColumn("{task.fields[msg]}"),
                TimeElapsedColumn(),
            )
            bar.start()
            tid = bar.add_task("t", total=cfg.epochs, msg="")
        except Exception:  # pragma: no cover
            bar = None
    try:
        for epoch in range(cfg.epochs):
            active = [r for r in runs if not r["stopped"]]
            if not active:
                break
            for r in active:
                r["head"].train()
            perm = rng.permutation(n)
            losses = np.zeros(len(active))
            for s in range(steps_per_epoch):
                pos = perm[s * bs : (s + 1) * bs]
                views = rng.integers(0, train_data.views, len(pos)) if use_views else None
                batch = train_data.get(pos, views)
                if aug.active:
                    batch = {**batch, **aug({k: batch[k] for k in in_shapes if k in batch})}
                target = y_train[torch.from_numpy(pos)]
                if mixup > 0:
                    lam = float(rng.beta(mixup, mixup))
                    p2 = torch.randperm(len(pos))
                    batch = {
                        k: (lam * v + (1 - lam) * v[p2]) if k in in_shapes else v for k, v in batch.items()
                    }
                    oh = torch.nn.functional.one_hot(target, task.out_dim).float()
                    target = lam * oh + (1 - lam) * oh[p2]
                for j, r in enumerate(active):
                    if hasattr(r["head"], "training_loss"):  # generative heads (flow matching)
                        loss = r["head"].training_loss(batch, target, task)
                    else:
                        loss = task.loss(r["head"](batch), target, batch)
                    r["opt"].zero_grad(set_to_none=True)
                    loss.backward()
                    r["opt"].step()
                    r["sched"].step()
                    losses[j] += loss.item()
            row: dict[str, Any] = {"epoch": epoch + 1}
            if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
                for j, r in enumerate(active):
                    tag = json.dumps(r["combo"]) if r["combo"] else "default"
                    row[f"{tag}/loss"] = losses[j] / steps_per_epoch
                    if generative:  # select samplers on their own objective, not on a point estimate
                        score = generative_val_loss(r["head"], task, val_data, y_val, cfg.seed)
                        row[f"{tag}/val_loss"] = score
                    else:
                        score = evaluate_head(r["head"], task, val_data)[task.primary]
                        row[f"{tag}/val_{task.primary}"] = score
                    if r["best"] is None or better(score, r["best"]):
                        r["best"], r["bad"], r["best_epoch"] = score, 0, epoch + 1
                        r["best_state"] = {k: v.detach().clone() for k, v in r["head"].state_dict().items()}
                    else:
                        r["bad"] += 1
                        if cfg.patience and r["bad"] >= cfg.patience:
                            r["stopped"] = True
            history.append(row)
            if bar is not None:
                best = [r["best"] for r in runs if r["best"] is not None]
                pick = (max if task.mode == "max" and not generative else min)(best) if best else float("nan")
                name = "loss" if generative else task.primary
                bar.update(tid, advance=1, msg=f"best val {name}={pick:.4f}")
    finally:
        if bar is not None:
            bar.stop()

    for r in runs:  # epochs=0 (e.g. pure zero-shot text init) or every run skipped evaluation
        if r["best"] is None:
            r["best"] = (
                generative_val_loss(r["head"], task, val_data, y_val, cfg.seed)
                if generative
                else evaluate_head(r["head"], task, val_data)[task.primary]
            )
            r["best_state"] = {k: v.detach().clone() for k, v in r["head"].state_dict().items()}
    best_run = None
    for r in runs:
        if r["best"] is not None and (best_run is None or better(r["best"], best_run["best"])):
            best_run = r
    assert best_run is not None
    best_run["head"].load_state_dict(best_run["best_state"])
    rows = [
        {
            **r["hp"],
            **{k: v for k, v in r["combo"].items() if k not in r["hp"]},
            ("val_loss" if generative else f"val_{task.primary}"): r["best"],
            "best_epoch": r["best_epoch"],
            "selected": r is best_run,
        }
        for r in runs
    ]
    best_run["head"].selected_hparams = best_run["hp"]  # type: ignore[attr-defined]
    return best_run["head"], rows, history


# ---------------------------------------------------------------------- persistence


def save_run(result: TrainResult, out_dir: str | Path) -> Path:
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    head = result.head
    state = {k: v.contiguous() for k, v in head.state_dict().items()}
    save_file(state, str(out / "head.safetensors"))
    if result.pca:
        save_file({k: v.contiguous() for k, v in result.pca.items()}, str(out / "pca.safetensors"))
    head_kwargs = dict(result.config.head_kwargs)
    sel = getattr(head, "selected_hparams", {})
    for k, v in sel.items():
        if k not in ("lr", "weight_decay"):
            head_kwargs[k] = v
    if result.config.head == "knn":
        head_kwargs.update({"k": head.k, "task_name": result.task.name, "bank_size": int(head.bank.shape[0])})
    cfg = {
        "fmht_version": __import__("fmht").__version__,
        "head": result.config.head,
        "head_class": type(head).__name__,
        "head_kwargs": head_kwargs,
        "inputs": result.inputs,
        "input_shapes": {k: list(v) for k, v in head.inputs.items()},
        "out_dim": head.out_dim,
        "task": result.task.state(),
        "features": result.feature_spec,
        "history": result.config.history,
        "train_config": result.config.flat(),
    }
    write_json(out / "config.json", cfg)
    write_json(
        out / "metrics.json", {"metrics": result.metrics, "timings": result.timings, "sweep": result.sweep}
    )
    if result.history:
        keys = sorted({k for r in result.history for k in r}, key=lambda k: (k != "epoch", k))
        lines = [",".join(keys)] + [",".join(str(r.get(k, "")) for k in keys) for r in result.history]
        (out / "history.csv").write_text("\n".join(lines) + "\n")
    return out


def load_head(run_dir: str | Path) -> tuple[Head, Task, dict[str, Any]]:
    from safetensors.torch import load_file

    from ..tasks import task_from_state

    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    task = task_from_state(cfg["task"])
    name = cfg["head"]
    cls = SOLVERS[name][0] if name in SOLVERS else HEADS[name]
    shapes = {k: tuple(v) for k, v in cfg["input_shapes"].items()}
    head = cls(shapes, cfg["out_dim"], None, **cfg["head_kwargs"])
    head.load_state_dict(load_file(str(run_dir / "head.safetensors")))
    head.eval()
    return head, task, cfg
