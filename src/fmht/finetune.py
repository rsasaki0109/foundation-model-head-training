"""Stage 2: LoRA fine-tuning of the top backbone blocks, starting from cached intermediate tokens.

Frozen features plus a head get you a strong baseline in seconds. Some tasks, such as
contact-rich manipulation, need features the frozen model does not provide, and the usual
answer, end-to-end fine-tuning, is out of reach on a CPU. This module keeps the fmht recipe:

1. extract the *intermediate* tokens once: ``fmht extract ... --pool tokens --layers 7``
   (the input of block 8 of a 12-block ViT), into a normal feature store;
2. take the best cached-feature head (``fmht train``) as the initial head;
3. train LoRA adapters on blocks 8..11 together with the head. The bottom 8 blocks are never
   recomputed, so one training step costs about one forward pass of the whole model.

At inference the adapters are merged into the backbone weights (no extra latency), and the
run directory works with :class:`~fmht.predict.Predictor`, ``fmht predict`` and
``fmht export --full`` like any other.
"""

from __future__ import annotations

import copy
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .backbones import pool_tokens
from .backbones.base import TokenOutput
from .store import FeatureStore
from .store.compress import apply_pca, load_pca
from .train.data import FeatureData
from .train.trainer import NON_INPUT_EXTRAS, load_head, split_indices
from .utils import Timer, configure_threads, write_json

LORA_FILE = "lora.safetensors"


class LoRALinear(nn.Module):
    """``base(x) + scale * x A^T B^T`` with a frozen ``base``; ``B`` starts at zero."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.scale = rank, alpha / rank
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))

    @property
    def weight(self) -> torch.Tensor:
        # effective weight, for modules that read ``.weight`` directly (torch's fused
        # TransformerEncoderLayer inference path)
        return self.base.weight + self.scale * (self.lora_b @ self.lora_a).to(self.base.weight.dtype)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale

    def merged(self) -> nn.Linear:
        lin = copy.deepcopy(self.base)
        with torch.no_grad():
            lin.weight += self.scale * (self.lora_b @ self.lora_a).to(lin.weight.dtype)
        return lin


def _lora_targets(block: nn.Module) -> list[tuple[nn.Module, str]]:
    # every Linear except attention output projections that the module reads as raw weights
    # (torch.nn.MultiheadAttention.out_proj)
    out = []
    for parent in block.modules():
        if isinstance(parent, nn.MultiheadAttention):
            continue
        for name, child in parent.named_children():
            if type(child) is nn.Linear:
                out.append((parent, name))
    return out


def add_lora(blocks: list[nn.Module], rank: int = 8, alpha: float = 16.0) -> list[LoRALinear]:
    """Wrap the Linear layers of ``blocks`` with LoRA adapters (in place)."""
    added = []
    for blk in blocks:
        for parent, name in _lora_targets(blk):
            lora = LoRALinear(getattr(parent, name), rank, alpha)
            setattr(parent, name, lora)
            added.append(lora)
    return added


def lora_state(blocks: list[nn.Module]) -> dict[str, torch.Tensor]:
    state = {}
    for i, blk in enumerate(blocks):
        for name, mod in blk.named_modules():
            if isinstance(mod, LoRALinear):
                state[f"{i}.{name}.lora_a"] = mod.lora_a.detach().clone()
                state[f"{i}.{name}.lora_b"] = mod.lora_b.detach().clone()
    return state


def merge_lora(blocks: list[nn.Module]) -> None:
    """Replace every LoRALinear in ``blocks`` by a plain Linear with the update folded in."""
    for blk in blocks:
        for parent in list(blk.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, name, child.merged())


def apply_lora_from_run(backbone: Any, run_dir: str | Path, cfg: dict[str, Any]) -> None:
    """Load a run's LoRA adapters into ``backbone`` and merge them (used by Predictor)."""
    from safetensors.torch import load_file

    lcfg = cfg["lora"]
    blocks = backbone.top_blocks(lcfg["start"])
    add_lora(blocks, lcfg["rank"], lcfg["alpha"])
    state = load_file(str(Path(run_dir) / LORA_FILE))
    for i, blk in enumerate(blocks):
        for name, mod in blk.named_modules():
            if isinstance(mod, LoRALinear):
                with torch.no_grad():
                    mod.lora_a.copy_(state[f"{i}.{name}.lora_a"])
                    mod.lora_b.copy_(state[f"{i}.{name}.lora_b"])
    merge_lora(blocks)


def _tokens_field(store: FeatureStore) -> tuple[str, int]:
    names = [f for f in store.fields if f == "tokens" or f.startswith("tokens@")]
    if len(names) != 1:
        raise ValueError(
            f"need exactly one 'tokens@<layer>' field (extract with --pool tokens --layers <k>); have {list(store.fields)}"
        )
    name = names[0]
    layer = int(name.split("@")[1]) if "@" in name else store.backbone["num_layers"] - 1
    return name, layer


def finetune(
    run_dir: str | Path,
    train_store: str | Path | FeatureStore,
    out_dir: str | Path,
    val_store: str | Path | FeatureStore | None = None,
    rank: int = 8,
    alpha: float = 16.0,
    epochs: int = 3,
    lr: float = 3e-4,
    head_lr: float = 1e-4,
    batch_size: int = 64,
    weight_decay: float = 0.0,
    val_fraction: float = 0.1,
    eval_every: int = 1,
    seed: int = 0,
    num_threads: int | None = None,
    progress: bool = True,
    save_epochs: bool = False,
    in_memory: bool | str = "auto",
) -> dict[str, Any]:
    """LoRA-fine-tune the blocks above the cached layer together with the head of ``run_dir``.

    Returns the metrics before fine-tuning and of the best epoch; writes a run directory.
    With ``save_epochs`` every evaluated epoch is also written as a complete run directory
    ``<out_dir>/epoch<N>`` (offline validation loss does not always predict closed-loop control).
    Token stores are large (about 200 KB per frame for a ViT-S): ``in_memory=False`` reads them
    from the memory-mapped store instead of loading them into RAM.
    """
    from safetensors.torch import save_file

    from .predict import backbone_from_spec

    threads = configure_threads(num_threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head, task, cfg = load_head(run_dir)
    if cfg.get("history"):
        raise NotImplementedError("fine-tuning heads with frame history is not supported yet")
    if cfg["features"].get("fused"):
        raise NotImplementedError("fine-tuning fused multi-backbone heads is not supported")
    pca = load_pca(run_dir)
    st = train_store if isinstance(train_store, FeatureStore) else FeatureStore.open(train_store)
    vst = None if val_store is None else (val_store if isinstance(val_store, FeatureStore) else FeatureStore.open(val_store))
    spec = cfg["features"]["backbone"]
    if st.backbone.get("model_id") != spec.get("model_id"):
        raise ValueError(f"store backbone {st.backbone.get('model_id')} != head backbone {spec.get('model_id')}")
    ex = cfg["features"]["extract"]
    if (ex.get("layers") or [-1]) not in ([-1], [spec["num_layers"] - 1]):
        raise NotImplementedError("fine-tuning heads trained on intermediate-layer features is not supported")
    tok_name, layer = _tokens_field(st)
    start = layer + 1
    bb = backbone_from_spec(spec, ex.get("image_size")).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    blocks = bb.top_blocks(start)
    if not blocks:
        raise ValueError(f"cached layer {layer} is the last layer: nothing above it to fine-tune")
    adapters = add_lora(blocks, rank, alpha)
    last = bb.spec.num_layers - 1
    pool, grid = ex.get("pool") or ["cls", "mean"], ex.get("patch_grid")
    s0 = int(ex.get("image_size") or spec.get("image_size") or 224)
    with torch.inference_mode():
        static_grid = tuple(int(v) for v in bb.forward_tokens(bb.preprocess([np.zeros((s0, s0, 3), np.uint8)]), [-1]).grid)

    extras_in = [n for n in head.inputs if n in st.extras]
    extra_fields = extras_in + [e for e in NON_INPUT_EXTRAS if e in st.extras]
    tasks = task.cfg.get("instructions")
    if "task_onehot" in head.inputs:
        extra_fields.append("task_index")
    if vst is not None:
        tr = FeatureData(st, [tok_name], None, in_memory, extra_fields, 0, tasks)
        va = FeatureData(vst, [tok_name], None, in_memory, extra_fields, 0, tasks)
    else:
        tr_idx, va_idx = split_indices(st, val_fraction, seed)
        tr = FeatureData(st, [tok_name], tr_idx, in_memory, extra_fields, 0, tasks)
        va = FeatureData(st, [tok_name], va_idx, in_memory, extra_fields, 0, tasks)
    y_tr = task.encode_targets(tr.targets())
    y_va = task.encode_targets(va.targets())

    def features(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = bb.forward_from(batch[tok_name], start)
        fields = pool_tokens(TokenOutput(hidden=[h], layers=[last], grid=static_grid), pool, last, grid)
        feats = {}
        for n in head.inputs:
            if n in fields:
                v = fields[n].float()
                if f"{n}.mean" in pca:
                    v = apply_pca(v, pca[f"{n}.mean"], pca[f"{n}.components"])
                feats[n] = v
            else:
                feats[n] = batch[n]
        for e in NON_INPUT_EXTRAS:
            if e in batch:
                feats[e] = batch[e]
        return feats

    generative = hasattr(head, "training_loss")

    def evaluate() -> tuple[float, dict[str, float]]:
        head.eval()
        outs, pads, losses = [], [], []
        with torch.random.fork_rng(), torch.inference_mode():
            torch.manual_seed(seed)
            for s in range(0, len(va), 256):
                pos = np.arange(s, min(len(va), s + 256))
                f = features(va.get(pos))
                outs.append(head(f))
                if "action_pad" in f:
                    pads.append(f["action_pad"])
                if generative:
                    losses.append(head.training_loss(f, y_va[torch.from_numpy(pos)], task).item() * len(pos))
        extra = {"action_pad": torch.cat(pads)} if pads else {}
        m = task.metrics(torch.cat(outs).float(), y_va, extra)
        score = sum(losses) / len(va) if generative else m[task.primary]
        return score, m

    def better(a: float, b: float) -> bool:
        return a < b if generative else task.better(a, b)

    params = [{"params": [p for a in adapters for p in (a.lora_a, a.lora_b)], "lr": lr, "weight_decay": weight_decay},
              {"params": list(head.parameters()), "lr": head_lr, "weight_decay": weight_decay}]
    opt = torch.optim.AdamW(params)
    n = len(tr)
    steps = max(1, n // batch_size) * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(1.0, k / steps))))

    def _save(out: Path, head_state: dict, lora: dict, epoch: int) -> None:
        out.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in head_state.items()}, str(out / "head.safetensors"))
        save_file({k: v.contiguous() for k, v in lora.items()}, str(out / LORA_FILE))
        if (Path(run_dir) / "pca.safetensors").exists():
            shutil.copy(Path(run_dir) / "pca.safetensors", out / "pca.safetensors")
        new_cfg = dict(cfg)
        new_cfg["lora"] = {"start": start, "rank": rank, "alpha": alpha, "from_run": str(run_dir),
                           "best_epoch": epoch, "epochs": epochs, "lr": lr, "head_lr": head_lr}
        write_json(out / "config.json", new_cfg)

    score0, m0 = evaluate()
    best = (score0, {k: v.detach().clone() for k, v in head.state_dict().items()}, lora_state(blocks), 0)
    history = [{"epoch": 0, "val_score": score0, **{f"val_{k}": v for k, v in m0.items()}}]
    bar = None
    if progress:
        try:
            from rich.progress import Progress

            bar = Progress()
            bar.start()
            tid = bar.add_task(f"finetune lora r{rank} blocks {start}-{last}", total=steps)
        except Exception:  # pragma: no cover
            bar = None
    with Timer() as t_fit:
        try:
            for epoch in range(epochs):
                head.train()
                perm = rng.permutation(n)
                total = 0.0
                for s in range(0, n - batch_size + 1, batch_size):
                    pos = np.sort(perm[s : s + batch_size])
                    f = features(tr.get(pos))
                    y = y_tr[torch.from_numpy(pos)]
                    loss = head.training_loss(f, y, task) if generative else task.loss(head(f), y, f)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                    total += loss.item()
                    if bar is not None:
                        bar.update(tid, advance=1)
                if (epoch + 1) % eval_every == 0 or epoch + 1 == epochs:
                    score, m = evaluate()
                    history.append({"epoch": epoch + 1, "train_loss": total / max(1, n // batch_size),
                                    "val_score": score, **{f"val_{k}": v for k, v in m.items()}})
                    if progress:
                        print(f"epoch {epoch + 1}: train {history[-1]['train_loss']:.4f}  val {score:.4f}", flush=True)
                    if save_epochs:
                        _save(Path(out_dir) / f"epoch{epoch + 1}", head.state_dict(), lora_state(blocks), epoch + 1)
                    if better(score, best[0]):
                        best = (score, {k: v.detach().clone() for k, v in head.state_dict().items()},
                                lora_state(blocks), epoch + 1)
        finally:
            if bar is not None:
                bar.stop()

    head.load_state_dict(best[1])
    out = Path(out_dir)
    _save(out, head.state_dict(), best[2], best[3])
    final = next(h for h in history if h["epoch"] == best[3])
    metrics = {
        "before": {k: v for k, v in history[0].items() if k.startswith("val_")},
        "after": {k: v for k, v in final.items() if k.startswith("val_")},
        "timings": {"fit_s": round(t_fit.elapsed, 1), "threads": threads, "train_samples": n,
                    "lora_params": sum(p.numel() for a in adapters for p in (a.lora_a, a.lora_b)),
                    "blocks": f"{start}-{last}"},
        "history": history,
    }
    write_json(out / "metrics.json", metrics)
    return metrics


__all__ = ["LoRALinear", "add_lora", "apply_lora_from_run", "finetune", "lora_state", "merge_lora"]
