"""Command line interface: ``fmht --help``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Freeze a foundation model, cache features once, train heads on a CPU.",
)
store_app = typer.Typer(no_args_is_help=True, help="Inspect, share and clean feature stores.")
app.add_typer(store_app, name="store")
inspect_app = typer.Typer(no_args_is_help=True, help="Visual inspection from photos of good parts only.")
app.add_typer(inspect_app, name="inspect")
console = Console()


def _csv(s: str | None, cast: Any = str) -> list[Any] | None:
    if s is None or s == "":
        return None
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def _num(v: str) -> Any:
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def _kv(s: str | None) -> dict[str, Any]:
    """'a=1,b=x' -> {'a': 1, 'b': 'x'}"""
    out: dict[str, Any] = {}
    for part in (s or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = _num(v.strip())
    return out


def _int_ranges(s: str) -> list[int]:
    """'0-3,7' -> [0, 1, 2, 3, 7]"""
    out: list[int] = []
    for part in s.split(","):
        if "-" in part.strip()[1:]:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def _sweep(s: str | None) -> dict[str, list[Any]]:
    """'lr=1e-3,3e-3 weight_decay=0,1e-4' -> {'lr': [...], 'weight_decay': [...]}"""
    out: dict[str, list[Any]] = {}
    for part in (s or "").split():
        k, v = part.split("=", 1)
        out[k] = [_num(x) for x in v.split(",")]
    return out


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:
        pass


# ---------------------------------------------------------------------- discovery


@app.command()
def models(family: str | None = typer.Option(None, help="dino | jepa | vlm | supervised | random")) -> None:
    """List curated backbones (any hf:/timm:/openclip: id also works)."""
    from .backbones import list_models

    t = Table("alias", "family", "params (M)", "target", "note")
    for e in list_models():
        if family and e.family != family:
            continue
        t.add_row(e.alias, e.family, f"{e.params_m:g}", e.target, ("[gated] " if e.gated else "") + e.note)
    console.print(t)


@app.command()
def heads() -> None:
    """List available heads."""
    from .heads import HEAD_INFO, is_solver

    t = Table("head", "kind", "description")
    for k, v in HEAD_INFO.items():
        t.add_row(k, "solver" if is_solver(k) else "sgd", v)
    console.print(t)


@app.command()
def doctor() -> None:
    """Show hardware/software info and CPU tuning advice."""
    from .utils import configure_threads, system_info

    configure_threads(None)
    info = system_info()
    t = Table("key", "value")
    for k, v in info.items():
        t.add_row(k, str(v))
    console.print(t)
    tips = []
    if not info.get("cuda"):
        tips.append(
            "CPU mode: start with `dinov2-s` (or `clip-b32` for speed) at 224px and the `logreg`/`ridge` heads."
        )
        if info.get("cpu_bf16"):
            tips.append("CPU supports bf16: try `fmht extract ... --precision bf16` (often 1.5-2x faster).")
        tips.append(
            "Use `--image-size` to trade accuracy for speed (tokens scale quadratically with resolution)."
        )
        tips.append("Use `--storage int8` to quarter the feature cache size (negligible accuracy loss).")
    for tip in tips:
        console.print(f"[green]tip[/] {tip}")


# ---------------------------------------------------------------------- core workflow


@app.command()
def extract(
    backbone: str = typer.Argument(..., help="alias (see `fmht models`) or hf:/timm:/openclip:/py: id"),
    data: str = typer.Argument(..., help="folder:/csv:/episodes:/tv:/hf:/seg:/synthetic: spec or a path"),
    split: str = typer.Option("train", help="comma separated splits, e.g. train,val,test"),
    out: Path | None = typer.Option(
        None, help="output dir (default: content-addressed cache); one subdir per split"
    ),
    pool: str = typer.Option("cls,mean", help="cls,mean,pooled,patch,max"),
    layers: str = typer.Option("-1", help="comma separated layer indices, e.g. -4,-1"),
    patch_grid: int | None = typer.Option(None, help="pool patch tokens to GxG (memory knob)"),
    views: int = typer.Option(1, help="1 clean + (views-1) augmented views cached per image"),
    augment: str = typer.Option("standard", help="light | standard | strong (for views > 1)"),
    storage: str = typer.Option("float16", help="float32 | float16 | bfloat16 | int8"),
    batch_size: int = typer.Option(32),
    workers: int = typer.Option(2, help="image decoding workers"),
    device: str = typer.Option("auto"),
    precision: str = typer.Option("auto", help="auto | fp32 | bf16 | fp16"),
    image_size: int | None = typer.Option(None, help="override input resolution"),
    quantize: str | None = typer.Option(None, help="int8: dynamic int8 backbone (CPU, experimental)"),
    threads: int | None = typer.Option(None),
    limit: int | None = typer.Option(None, help="random subset of N samples per split"),
    shard: str | None = typer.Option(
        None, help="i/n: extract only shard i of n (multi-machine); merge with `fmht store merge`"
    ),
    chunk: int | None = typer.Option(None, help="episodes/lerobot: action chunk length"),
    camera: str | None = typer.Option(None, help="episodes/lerobot: camera key, e.g. observation.images.top"),
    episodes: str | None = typer.Option(None, help="episodes/lerobot: episode indices, e.g. 0-49 or 0,3,7"),
    overwrite: bool = typer.Option(False),
) -> None:
    """Run the frozen backbone once and cache features (resumable)."""
    from .backbones import load_backbone
    from .data import SubsetSource, open_source
    from .extract import ExtractConfig
    from .extract import extract as do_extract

    cfg = ExtractConfig(
        pool=_csv(pool) or ["cls", "mean"],
        layers=_csv(layers, int) or [-1],
        patch_grid=patch_grid,
        views=views,
        augment=augment,
        storage=storage,
        batch_size=batch_size,
        num_workers=workers,
        device=device,
        precision=precision,
        image_size=image_size,
        quantize=quantize,
        num_threads=threads,
    )
    bb = load_backbone(backbone, image_size=image_size)
    kw: dict[str, Any] = {}
    if chunk:
        kw["chunk"] = chunk
    if camera:
        kw["camera"] = camera
    if episodes:
        kw["episodes"] = _int_ranges(episodes)
    for sp in _csv(split) or ["train"]:
        src = open_source(data, split=sp, **kw)
        if limit:
            src = SubsetSource(src, n=limit)
        if shard:
            from .data import ShardSource

            i, n = (int(x) for x in shard.split("/"))
            src = ShardSource(src, i, n)
        dest = (out / sp) if out else None
        st = do_extract(bb, src, dest, split=sp, config=cfg, overwrite=overwrite)
        s = st.summary()
        console.print(
            f"[bold green]{sp}[/] -> {st.path}  ({s['n']} samples, {s['size_mb']} MB, {st.meta['stats'].get('images_per_sec')} img/s)"
        )


@app.command("train")
def train_cmd(
    train: str = typer.Option(
        ..., "--train", help="feature store path (comma separated = multi-backbone fusion)"
    ),
    val: str | None = typer.Option(None, help="validation store(s); default: hold out --val-fraction"),
    test: str | None = typer.Option(None, help="test store(s) evaluated after training"),
    head: str = typer.Option("linear", help="see `fmht heads`"),
    task: str | None = typer.Option(
        None, help="classification | multilabel | regression | policy | segmentation"
    ),
    inputs: str | None = typer.Option(None, help="feature fields, e.g. cls,mean or patch (default: auto)"),
    epochs: int = typer.Option(30),
    batch_size: int = typer.Option(256),
    lr: float = typer.Option(1e-3),
    weight_decay: float = typer.Option(1e-4),
    sweep: str | None = typer.Option(None, help="'lr=1e-3,3e-3 weight_decay=0,1e-4' (trained in parallel)"),
    head_args: str | None = typer.Option(None, help="'hidden=1024,dropout=0.2'"),
    feature_aug: str | None = typer.Option(
        None, help="'noise=0.1,dropout=0.1,mixup=0.2,token_drop=0.25,hflip=0.5'"
    ),
    label_smoothing: float = typer.Option(0.0),
    history: int = typer.Option(0, help="policy: stack previous k frames"),
    patience: int = typer.Option(0),
    no_views: bool = typer.Option(False, help="ignore cached augmented views"),
    text_init: str | None = typer.Option(
        None, help="zero-shot init prompts, e.g. 'a photo of a {}.' (VLM, --inputs pooled)"
    ),
    out: Path | None = typer.Option(None, help="run directory (saves head + metrics)"),
    threads: int | None = typer.Option(None),
    seed: int = typer.Option(0),
) -> None:
    """Train a head on cached features."""
    from .train import TrainConfig
    from .train import train as do_train

    cfg = TrainConfig(
        head=head,
        task=task,
        inputs=_csv(inputs),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        sweep=_sweep(sweep),
        head_kwargs=_kv(head_args),
        feature_aug=_kv(feature_aug),
        label_smoothing=label_smoothing,
        history=history,
        patience=patience,
        use_views=not no_views,
        text_init=[text_init] if text_init else None,
        out_dir=str(out) if out else None,
        num_threads=threads,
        seed=seed,
    )
    res = do_train(_csv(train), _csv(val), cfg, test_stores=_csv(test))
    t = Table("metric", "value")
    for k, v in res.metrics.items():
        t.add_row(k, f"{v:.4f}")
    for k in ("fit_s", "total_s", "peak_rss_mb", "head_params", "train_samples"):
        t.add_row(k, str(res.timings[k]))
    console.print(t)
    if len(res.sweep) > 1:
        st = Table(*res.sweep[0].keys(), title="sweep")
        for r in res.sweep:
            st.add_row(*[f"{v:.4g}" if isinstance(v, float) else str(v) for v in r.values()])
        console.print(st)
    if res.run_dir:
        console.print(f"saved -> {res.run_dir}")


@app.command("eval")
def eval_cmd(
    run: Path = typer.Argument(...),
    store: str = typer.Argument(..., help="feature store(s), comma separated for fused runs"),
) -> None:
    """Evaluate a trained head on a feature store."""
    from .train import FeatureData, evaluate_head, load_head
    from .train.trainer import NON_INPUT_EXTRAS, _as_stores

    head, task, cfg = load_head(run)
    stores = _as_stores(_csv(store))
    base = stores[0]
    feat = [n for n in cfg["inputs"] if n not in base.extras and "~h" not in n]
    extras = [n for n in cfg["inputs"] if n in base.extras] + [
        e for e in NON_INPUT_EXTRAS if e in base.extras
    ]
    data = FeatureData(stores, feat, None, "auto", extras, cfg.get("history", 0))
    console.print_json(json.dumps(evaluate_head(head, task, data)))


@app.command()
def predict(
    run: Path = typer.Argument(...),
    images: list[Path] = typer.Argument(...),
    device: str = typer.Option("auto"),
    top: int = typer.Option(3),
    task: str | None = typer.Option(None, help="language instruction (language-conditioned policies)"),
) -> None:
    """Run backbone + head on image files."""
    from .predict import Predictor

    p = Predictor.load(run, device=device)
    out = p.predict([str(i) for i in images], task=task)
    for i, path in enumerate(images):
        if "probs" in out and "label" in out:
            probs = out["probs"][i]
            k = min(top, len(probs))
            vals, idx = probs.topk(k)
            classes = p.task.cfg["classes"]
            console.print(
                f"{path}: " + ", ".join(f"{classes[j]} {v:.3f}" for v, j in zip(vals.tolist(), idx.tolist()))
            )
        else:
            first = next(iter(out.values()))
            console.print(f"{path}: {first[i].tolist() if hasattr(first[i], 'tolist') else first[i]}")


@app.command()
def export(
    run: Path = typer.Argument(...),
    out: Path = typer.Argument(Path("head.onnx")),
    full: bool = typer.Option(
        False, "--full", help="backbone + pooling + head in one graph (pixels -> output)"
    ),
) -> None:
    """Export a trained head (or, with --full, the whole image -> output pipeline) to ONNX."""
    from .predict import Predictor

    p = Predictor.load(run, device="cpu")
    path = p.export_onnx(out, full=full)
    console.print(f"exported -> {path}" + (f" (preprocessing: {path}.json)" if full else ""))


@app.command()
def latency(
    run: Path = typer.Argument(...),
    device: str = typer.Option("cpu"),
    threads: int | None = typer.Option(None),
) -> None:
    """Measure end-to-end single-image latency (backbone + head)."""
    from .predict import Predictor
    from .utils import configure_threads

    configure_threads(threads)
    console.print_json(json.dumps(Predictor.load(run, device=device).latency()))


# ---------------------------------------------------------------------- benchmarks / recipes


@app.command()
def bench(
    backbones: str = typer.Option("toy-vit,dinov2-s", help="comma separated"),
    data: str = typer.Option("synthetic:shapes"),
    heads: str = typer.Option("ncm,knn,ridge,logreg,linear,mlp"),
    train_split: str = typer.Option("train"),
    test_split: str = typer.Option("test"),
    limit_train: int | None = typer.Option(None),
    limit_test: int | None = typer.Option(None),
    pool: str = typer.Option("cls,mean"),
    storage: str = typer.Option("float16"),
    image_size: int | None = typer.Option(None),
    batch_size: int = typer.Option(32),
    precision: str = typer.Option("auto"),
    price_per_hour: float = typer.Option(0.0, help="instance price, for $ columns"),
    out: Path = typer.Option(Path("runs/bench")),
) -> None:
    """Benchmark (backbones x heads): accuracy, time, memory, cost."""
    from .bench import benchmark, to_markdown
    from .extract import ExtractConfig

    cfg = ExtractConfig(
        pool=_csv(pool) or ["cls", "mean"],
        storage=storage,
        image_size=image_size,
        batch_size=batch_size,
        precision=precision,
    )
    rep = benchmark(
        _csv(backbones) or [],
        data,
        _csv(heads) or [],
        train_split=train_split,
        test_split=test_split,
        limit_train=limit_train,
        limit_test=limit_test,
        extract_cfg=cfg,
        out_dir=out,
        price_per_hour=price_per_hour,
    )
    console.print(to_markdown(rep["rows"], rep["system"]))
    console.print(f"saved -> {out}/results.json, results.md")


@app.command()
def estimate(
    backbone: str = typer.Argument(...),
    images: int = typer.Option(100_000, help="dataset size"),
    views: int = typer.Option(1),
    image_size: int | None = typer.Option(None),
    batch_size: int = typer.Option(32),
    precision: str = typer.Option("fp32"),
    device: str = typer.Option("cpu"),
    threads: int | None = typer.Option(None),
    price_per_hour: float = typer.Option(0.0),
) -> None:
    """Measure throughput and estimate how long extraction of N images takes."""
    from .bench import estimate as do_estimate

    console.print_json(
        json.dumps(
            do_estimate(
                backbone, images, views, batch_size, image_size, precision, device, threads, price_per_hour
            )
        )
    )


@app.command()
def run(recipe: Path = typer.Argument(..., help="YAML recipe")) -> None:
    """Run a YAML recipe (extract + several heads + report)."""
    from .bench import to_markdown
    from .recipe import run_recipe

    rep = run_recipe(recipe)
    console.print(to_markdown(rep["rows"], rep["system"]))


@app.command("demo-data")
def demo_data(
    kind: str = typer.Argument("reach", help="reach"),
    out: Path = typer.Argument(Path("data/reach")),
    episodes: int = typer.Option(40),
    steps: int = typer.Option(30),
    dart_noise: float = typer.Option(0.02, help="noise on executed actions (recovery data)"),
    goals: int = typer.Option(1, help=">1: several coloured goals + a language instruction per episode"),
) -> None:
    """Generate an offline toy dataset (reach: visuomotor episodes for policy heads)."""
    from .data import make_reach_episodes

    if kind != "reach":
        raise typer.BadParameter("only 'reach' is available (classification demo: synthetic:shapes)")
    console.print(f"wrote -> {make_reach_episodes(out, episodes, steps, dart_noise=dart_noise, goals=goals)}")


@app.command()
def world(
    store: Path = typer.Argument(..., help="episode feature store (episodes: / lerobot:)"),
    field: str = typer.Option("cls", help="feature field to model (cls, mean, pooled, patch, ...)"),
    horizon: int = typer.Option(1, help="predict z[t+horizon] from z[t] and the next `horizon` actions"),
    kind: str = typer.Option("ridge", help="ridge (closed form) | mlp"),
    epochs: int = typer.Option(50),
    out: Path | None = typer.Option(None),
) -> None:
    """Fit a feature-space world model (DINO-WM style) and report it against the copy baseline."""
    from .world import fit_world_model

    _, m = fit_world_model(store, field=field, horizon=horizon, kind=kind, epochs=epochs, out_dir=out)
    t = Table("metric", "train", "val")
    for k in ("mse", "mse_copy", "mse_vs_copy", "r2_delta", "cos"):
        t.add_row(k, f"{m['train_' + k]:.4f}", f"{m['val_' + k]:.4f}")
    t.add_row("mse (action at mean)", "", f"{m['val_mse_mean_action']:.4f}")
    console.print(t)
    console.print(
        f"{m['train_pairs']} train / {m['val_pairs']} val transitions" + (f" -> {out}" if out else "")
    )


@app.command()
def finetune(
    run_dir: Path = typer.Argument(..., help="run directory of a head trained on cached features"),
    store: Path = typer.Argument(
        ..., help="store of intermediate tokens: extract --pool tokens --layers <k>"
    ),
    out: Path = typer.Option(..., help="output run directory"),
    val_store: Path | None = typer.Option(None),
    rank: int = typer.Option(8, help="LoRA rank"),
    alpha: float = typer.Option(16.0, help="LoRA scale numerator (update scale = alpha / rank)"),
    epochs: int = typer.Option(3),
    lr: float = typer.Option(3e-4, help="LoRA learning rate"),
    head_lr: float = typer.Option(1e-4, help="head learning rate"),
    batch_size: int = typer.Option(64),
    val_fraction: float = typer.Option(0.1),
    seed: int = typer.Option(0),
    save_epochs: bool = typer.Option(
        False, help="also write every epoch to <out>/epoch<N> (pick in closed loop)"
    ),
    memmap: bool = typer.Option(False, help="read tokens from disk instead of loading them into RAM"),
) -> None:
    """Stage 2: LoRA-fine-tune the blocks above the cached layer together with a trained head."""
    from .finetune import finetune as _finetune

    m = _finetune(
        run_dir,
        store,
        out,
        val_store=val_store,
        rank=rank,
        alpha=alpha,
        epochs=epochs,
        lr=lr,
        head_lr=head_lr,
        batch_size=batch_size,
        val_fraction=val_fraction,
        seed=seed,
        save_epochs=save_epochs,
        in_memory=False if memmap else "auto",
    )
    t = Table("metric", "before", "after")
    for k, v in m["before"].items():
        t.add_row(k, f"{v:.4f}", f"{m['after'][k]:.4f}")
    console.print(t)
    tm = m["timings"]
    console.print(f"blocks {tm['blocks']}, {tm['lora_params']:,} LoRA params, {tm['fit_s']} s -> {out}")


# ---------------------------------------------------------------------- store management


@inspect_app.command("fit")
def inspect_fit(
    good: Path = typer.Argument(..., help="folder with photos of good parts"),
    out: Path = typer.Option(Path("runs/inspector"), "--out", "-o"),
    backbone: str = typer.Option("dinov2-s"),
    image_size: int | None = typer.Option(
        None, help="default 448; smaller is faster and misses small defects"
    ),
    max_images: int = typer.Option(50, help="good photos to use (more is better and slower)"),
    sigma: float = typer.Option(1.0, help="strictness: lower misses fewer defects, raises more false alarms"),
    whole_frame: bool = typer.Option(False, "--whole-frame", help="also judge the background"),
    bad: Path | None = typer.Option(
        None, "--bad", help="folder with a few photos of defects, if you have any"
    ),
    device: str = typer.Option("auto"),
) -> None:
    """Learn what good parts look like. No defect photos needed, but a few help."""
    from .inspection import Inspector, draw_area, list_images

    try:
        with console.status("reading good photos...") as status:
            ins = Inspector.fit(
                good,
                backbone,
                image_size,
                max_images,
                sigma,
                whole_frame,
                device,
                progress=lambda i, n: status.update(f"reading good photos {i}/{n}"),
            )
            if bad is not None:
                photos = list_images(bad)
                if not photos:
                    raise ValueError(f"no photos in {bad}")
                status.update(f"reading {len(photos)} photos of defects")
                ins.add_bad(*photos)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    ins.save(out)
    n = ins.config["n_good"]
    known = ins.config.get("n_defects", 0)
    also = f" and {known} photos of defects" if known else ""
    console.print(f"learned {n} good photos{also}, threshold {ins.threshold:.4f} -> {out}")
    draw_area(list_images(good)[0], ins).save(out / "area.jpg")
    share = 100 * float(ins.area.float().mean())
    console.print(f"judging {share:.0f}% of the frame; dark parts of {out / 'area.jpg'} are ignored")
    if n < 20:
        console.print("[yellow]fewer than 20 good photos: expect an unreliable threshold[/yellow]")


@inspect_app.command("run")
def inspect_run(
    model: Path = typer.Argument(..., help="folder written by `fmht inspect fit`"),
    images: Path = typer.Argument(..., help="folder with photos to judge"),
    out: Path = typer.Option(Path("inspection"), "--out", "-o", help="results.csv, report.html, ng/"),
    watch: bool = typer.Option(False, "--watch", help="keep running and judge new photos as they arrive"),
    device: str = typer.Option("auto"),
) -> None:
    """Judge a folder of photos: OK / NG, CSV, and a report with the suspicious area marked.

    False alarm? Move its picture from ng/ to confirmed_good/ and similar parts will pass.
    Missed a defect? Copy its photo to confirmed_bad/ and similar defects will be found.
    """
    from .inspection import Inspector, inspect_folder

    def show(name: str, v: Any) -> None:
        if v is None:
            console.print(f"[yellow]ERROR[/yellow] {name} (unreadable)")
        else:
            color = "red" if v.ng else "green"
            console.print(f"[{color}]{v.label}[/{color}] {name}  x{v.ratio:.2f}  {v.ms:.0f} ms")

    try:
        ins = Inspector.load(model, device)
        if watch:
            console.print(f"watching {images} (Ctrl+C to stop)")
        inspect_folder(
            ins,
            images,
            out,
            watch=watch,
            on_result=show,
            model_dir=model,
            on_feedback=lambda name, outcome: console.print(f"[cyan]confirmed[/cyan] {name}: {outcome}"),
        )
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    except KeyboardInterrupt:
        console.print("stopped")
    console.print(f"report -> {out / 'report.html'}")


@inspect_app.command("test")
def inspect_test(
    model: Path = typer.Argument(...),
    good: Path = typer.Argument(..., help="good photos NOT used in fit"),
    bad: Path = typer.Argument(..., help="photos of defective parts"),
    device: str = typer.Option("auto"),
) -> None:
    """Acceptance test: how many defects are missed, how many good parts are rejected."""
    from .inspection import Inspector, acceptance, list_images

    try:
        r = acceptance(Inspector.load(model, device), list_images(good), list_images(bad))
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    console.print(f"missed defects: {r['missed']}/{r['bad']}   false alarms: {r['false_alarms']}/{r['good']}")
    console.print(f"AUROC {r['auroc']:.3f} at threshold {r['threshold']:.4f}")


@store_app.command("ls")
def store_ls(root: Path | None = typer.Argument(None, help="default: the fmht cache")) -> None:
    """List feature stores under a directory."""
    from .store import FeatureStore
    from .utils import cache_root

    root = root or cache_root() / "features"
    t = Table("path", "backbone", "n", "views", "fields", "MB", "complete")
    for meta in sorted(root.rglob("meta.json")):
        s = FeatureStore.open(meta.parent).summary()
        t.add_row(
            str(meta.parent),
            str(s["backbone"]),
            str(s["n"]),
            str(s["views"]),
            ", ".join(s["fields"]),
            str(s["size_mb"]),
            str(s["complete"]),
        )
    console.print(t)


@store_app.command("info")
def store_info(path: Path) -> None:
    """Show a feature store's metadata."""
    from .store import FeatureStore

    st = FeatureStore.open(path)
    console.print_json(
        json.dumps(
            {
                **st.summary(),
                "backbone_spec": st.backbone,
                "extract": st.meta.get("extract"),
                "stats": st.meta.get("stats"),
            },
            default=str,
        )
    )


@store_app.command("push")
def store_push(path: Path, repo_id: str, public: bool = typer.Option(False)) -> None:
    """Upload a feature store to the Hugging Face Hub (dataset repo)."""
    from .store import push_store

    console.print(push_store(path, repo_id, private=not public))


@store_app.command("pull")
def store_pull(repo_id: str, out: Path | None = typer.Option(None)) -> None:
    """Download a feature store from the Hugging Face Hub."""
    from .store import pull_store

    console.print(f"downloaded -> {pull_store(repo_id, out)}")


@store_app.command("merge")
def store_merge(out: Path, stores: list[Path]) -> None:
    """Concatenate stores (e.g. shards from several machines) into one."""
    from .store import merge_stores

    st = merge_stores(stores, out)
    console.print(f"merged {len(stores)} stores -> {st.path} ({st.n} samples)")


@store_app.command("compress")
def store_compress(
    src: Path,
    out: Path,
    field: list[str] = typer.Option([], "--field", help="field=dim, e.g. --field patch=64 (repeatable)"),
    like: Path | None = typer.Option(
        None, help="reuse the projection of a compressed store (val/test splits)"
    ),
) -> None:
    """PCA-compress fields (mostly patch tokens); the projection travels with trained heads."""
    from .store import compress_store

    dims = {}
    for f in field:
        name, _, k = f.partition("=")
        if not k.isdigit():
            raise typer.BadParameter(f"expected field=dim, got {f!r}")
        dims[name] = int(k)
    st = compress_store(src, out, dims or None, like=like)
    for name, info in st.meta["pca"].items():
        console.print(
            f"{name}: {info['from_dim']} -> {info['dim']} dims, {100 * info['explained']:.1f}% variance kept"
        )
    console.print(f"-> {st.path} ({st.summary()['size_mb']} MB)")


@store_app.command("gc")
def store_gc(root: Path | None = typer.Argument(None), yes: bool = typer.Option(False, "--yes")) -> None:
    """Delete incomplete (abandoned) stores."""
    import shutil

    from .store import FeatureStore
    from .utils import cache_root

    root = root or cache_root() / "features"
    for meta in root.rglob("meta.json"):
        st = FeatureStore.open(meta.parent)
        if not st.complete:
            console.print(f"incomplete: {st.path}")
            if yes:
                shutil.rmtree(st.path)


if __name__ == "__main__":  # pragma: no cover
    app()
