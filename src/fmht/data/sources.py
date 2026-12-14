"""Dataset sources.

A source is an indexable collection of :class:`Sample` with a cheap ``fingerprint``
(used in the feature-cache key) and ``meta`` describing targets (task hint, classes).

Accepted spec strings (``open_source``)::

    folder:path/to/imagenet_style      # root/<class>/<img>
    csv:labels.csv | jsonl:labels.jsonl  # path,label  or  path,t0,t1,...
    episodes:path/to/episodes          # robotics: *.npz with images/actions[/state]
    seg:path/to/root                   # segmentation: images/ + masks/
    lerobot:lerobot/pusht              # LeRobot dataset (Hub repo id or local path; v3.0 / v2.x)
    tv:CIFAR10  tv:Flowers102 ...      # torchvision datasets (download=True)
    hf:beans                           # Hugging Face datasets (image + label columns)
    synthetic:shapes | synthetic:reach # offline toy datasets for demos/tests
    path/to/dir                        # auto: folder or episodes
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..utils import stable_hash

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Sample:
    key: str
    image: Any  # PIL image, ndarray, or list of frames (video)
    target: Any = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)


class Source(Sequence):
    """Base class. Subclasses fill ``self.meta`` and implement ``__len__``/``__getitem__``."""

    meta: dict[str, Any]

    def fingerprint(self) -> dict[str, Any]:
        return {"type": type(self).__name__, "n": len(self)}

    def target_array(self) -> np.ndarray | None:
        """Optionally return all targets without decoding images (fast path)."""
        return None


def _load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class ImageFolderSource(Source):
    def __init__(self, root: str | Path, classes: list[str] | None = None):
        self.root = Path(root)
        self.classes = classes or sorted(d.name for d in self.root.iterdir() if d.is_dir())
        self.items: list[tuple[Path, int]] = []
        for ci, c in enumerate(self.classes):
            d = self.root / c
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if p.suffix.lower() in IMG_EXT:
                    self.items.append((p, ci))
        self.meta = {"task": "classification", "classes": self.classes}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Sample:
        p, y = self.items[i]
        return Sample(str(p.relative_to(self.root)), _load_image(p), y)

    def fingerprint(self) -> dict[str, Any]:
        sig = [(str(p.relative_to(self.root)), p.stat().st_size, int(p.stat().st_mtime), y) for p, y in self.items]
        return {"type": "folder", "root": str(self.root.resolve()), "n": len(self), "files": stable_hash(sig)}

    def target_array(self) -> np.ndarray:
        return np.array([y for _, y in self.items], dtype=np.int64)


class ManifestSource(Source):
    """CSV/JSONL with a ``path`` column and either ``label`` (class name/int) or numeric target columns."""

    def __init__(self, path: str | Path, root: str | Path | None = None, classes: list[str] | None = None):
        self.path = Path(path)
        self.root = Path(root) if root else self.path.parent
        if self.path.suffix == ".jsonl":
            rows = [json.loads(ln) for ln in self.path.read_text().splitlines() if ln.strip()]
        else:
            with open(self.path, newline="") as f:
                rows = list(csv.DictReader(f))
        self.rows = rows
        if rows and "label" in rows[0]:
            labels = [str(r["label"]) for r in rows]
            if classes is None:
                uniq = sorted(set(labels), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
                classes = uniq
            self.classes = classes
            idx = {c: i for i, c in enumerate(classes)}
            if any(";" in lbl for lbl in labels):  # multi-label "a;b"
                all_c = sorted({c for lbl in labels for c in lbl.split(";") if c})
                self.classes = all_c
                ci = {c: i for i, c in enumerate(all_c)}
                self.targets = np.zeros((len(rows), len(all_c)), np.float32)
                for i, lbl in enumerate(labels):
                    for c in lbl.split(";"):
                        if c:
                            self.targets[i, ci[c]] = 1
                self.meta = {"task": "multilabel", "classes": self.classes}
            else:
                self.targets = np.array([idx[lbl] for lbl in labels], np.int64)
                self.meta = {"task": "classification", "classes": self.classes}
        else:
            cols = [k for k in (rows[0] if rows else {}) if k != "path"]
            self.targets = np.array([[float(r[c]) for c in cols] for r in rows], np.float32)
            self.meta = {"task": "regression", "target_names": cols}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Sample:
        p = self.root / self.rows[i]["path"]
        return Sample(self.rows[i]["path"], _load_image(p), self.targets[i])

    def fingerprint(self) -> dict[str, Any]:
        return {"type": "manifest", "path": str(self.path.resolve()), "hash": stable_hash(self.rows)}

    def target_array(self) -> np.ndarray:
        return self.targets


class ArraySource(Source):
    """In-memory images (N,H,W,3 uint8 or list of PIL) with targets."""

    def __init__(self, images: Any, targets: Any = None, meta: dict[str, Any] | None = None, extras: dict[str, np.ndarray] | None = None, name: str = "array"):
        self.images = images
        self.targets = None if targets is None else np.asarray(targets)
        self.extras = extras or {}
        self.meta = meta or {}
        self.name = name

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> Sample:
        im = self.images[i]
        if isinstance(im, np.ndarray):
            im = Image.fromarray(im)
        t = None if self.targets is None else self.targets[i]
        return Sample(f"{self.name}/{i}", im, t, {k: v[i] for k, v in self.extras.items()})

    def fingerprint(self) -> dict[str, Any]:
        first = np.asarray(self[0].image) if len(self) else np.zeros(1)
        last = np.asarray(self[len(self) - 1].image) if len(self) else np.zeros(1)
        tgt = None if self.targets is None else stable_hash(self.targets.tolist())
        return {"type": "array", "name": self.name, "n": len(self), "probe": stable_hash([first.sum().item(), last.sum().item(), tgt])}

    def target_array(self) -> np.ndarray | None:
        return self.targets


class TorchvisionSource(Source):
    def __init__(self, name: str, root: str | Path = "data", split: str = "train", **kwargs: Any):
        import torchvision.datasets as tvd

        cls = getattr(tvd, name)
        self.name, self.split = name, split
        try:
            self.ds = cls(str(root), train=(split == "train"), download=True, **kwargs)
        except TypeError:
            self.ds = cls(str(root), split=split, download=True, **kwargs)
        classes = getattr(self.ds, "classes", None)
        self.meta = {"task": "classification", "classes": list(classes) if classes else None}

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> Sample:
        im, y = self.ds[i]
        return Sample(f"{self.name}/{self.split}/{i}", im, int(y))

    def fingerprint(self) -> dict[str, Any]:
        return {"type": "torchvision", "name": self.name, "split": self.split, "n": len(self)}

    def target_array(self) -> np.ndarray | None:
        t = getattr(self.ds, "targets", None) or getattr(self.ds, "_labels", None)
        return None if t is None else np.asarray(t, dtype=np.int64)


class HFDatasetSource(Source):
    def __init__(self, name: str, split: str = "train", image_key: str | None = None, label_key: str | None = None, config: str | None = None):
        from datasets import load_dataset

        self.ds = load_dataset(name, config, split=split)
        feats = self.ds.features
        self.image_key = image_key or next(k for k, v in feats.items() if type(v).__name__ == "Image")
        self.label_key = label_key or next((k for k in ("label", "labels", "fine_label", "target") if k in feats), None)
        names = getattr(feats.get(self.label_key), "names", None) if self.label_key else None
        self.name, self.split = name, split
        self.meta = {"task": "classification" if names is not None else "regression", "classes": names}

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> Sample:
        row = self.ds[i]
        return Sample(f"{self.name}/{self.split}/{i}", row[self.image_key], row[self.label_key] if self.label_key else None)

    def fingerprint(self) -> dict[str, Any]:
        return {"type": "hf", "name": self.name, "split": self.split, "fp": getattr(self.ds, "_fingerprint", len(self))}

    def target_array(self) -> np.ndarray | None:
        if self.label_key is None:
            return None
        return np.asarray(self.ds[self.label_key])


class EpisodeSource(Source):
    """Robot demonstrations: a directory of ``*.npz`` episodes.

    Each episode has ``images`` (T,H,W,3 uint8) [or ``images_<cam>`` for several cameras,
    only the first is used unless ``camera`` is given], ``actions`` (T,A) and optionally
    ``state`` (T,S), ``success`` (scalar) and ``task`` (a language instruction string). Every
    frame becomes a sample whose target is the next ``chunk`` actions (action chunking, padded
    with the last action), with extras ``state``, ``episode_index``, ``frame_index``,
    ``action_pad`` (mask of padded steps) and, when episodes carry instructions, ``task_index``
    (into ``meta["tasks"]``) for language-conditioned policies.

    An episode may instead give ``action_chunks`` (T,C,A) with C >= ``chunk``: the expert's own
    chunk from every frame. Use it when the frames were not reached by the expert, as in
    DAgger, where consecutive expert labels along the policy's path are not a feasible chunk.
    """

    def __init__(self, root: str | Path, chunk: int = 8, camera: str | None = None, episodes: list[int] | None = None, stride: int = 1):
        self.root = Path(root)
        files = sorted(self.root.glob("*.npz"))
        if episodes is not None:
            files = [files[i] for i in episodes]
        self.files, self.chunk, self.camera = files, chunk, camera
        self.index: list[tuple[int, int]] = []
        self._cache: dict[int, dict[str, np.ndarray]] = {}
        self.lengths = []
        adim = sdim = None
        ep_tasks: list[str | None] = []
        for ei, f in enumerate(files):
            with np.load(f) as z:
                t = len(z["actions"])
                adim = z["actions"].shape[-1]
                sdim = z["state"].shape[-1] if "state" in z else None
                ep_tasks.append(str(z["task"]) if "task" in z.files else None)
            self.lengths.append(t)
            self.index.extend((ei, fi) for fi in range(0, t, stride))
        self.tasks = sorted({t for t in ep_tasks if t is not None})
        self.ep_task = [self.tasks.index(t) if t is not None else 0 for t in ep_tasks]
        self.meta = {"task": "policy", "action_dim": adim, "state_dim": sdim, "chunk": chunk, "episodes": len(files)}
        if self.tasks:
            self.meta["tasks"] = self.tasks

    def _episode(self, ei: int) -> dict[str, np.ndarray]:
        if ei not in self._cache:
            if len(self._cache) > 4:
                self._cache.pop(next(iter(self._cache)))
            with np.load(self.files[ei]) as z:
                self._cache[ei] = {k: z[k] for k in z.files}
        return self._cache[ei]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Sample:
        ei, fi = self.index[i]
        ep = self._episode(ei)
        key = f"images_{self.camera}" if self.camera else ("images" if "images" in ep else next(k for k in ep if k.startswith("images")))
        acts = ep["actions"].astype(np.float32)
        t = len(acts)
        if "action_chunks" in ep:  # per-frame expert chunks (DAgger relabelling)
            target = ep["action_chunks"][fi, : self.chunk].astype(np.float32)
            pad = np.zeros(self.chunk, np.float32)
        else:
            target = acts[np.minimum(np.arange(fi, fi + self.chunk), t - 1)]
            pad = (np.arange(fi, fi + self.chunk) >= t).astype(np.float32)
        extras = {
            "episode_index": np.array(ei, np.int64),
            "frame_index": np.array(fi, np.int64),
            "action_pad": pad,
        }
        if "state" in ep:
            extras["state"] = ep["state"][fi].astype(np.float32)
        if self.tasks:
            extras["task_index"] = np.array(self.ep_task[ei], np.int64)
        return Sample(f"{self.files[ei].stem}/{fi}", Image.fromarray(ep[key][fi]), target, extras)

    def fingerprint(self) -> dict[str, Any]:
        sig = [(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in self.files]
        return {"type": "episodes", "root": str(self.root.resolve()), "chunk": self.chunk, "camera": self.camera, "files": stable_hash(sig), "n": len(self)}


class SubsetSource(Source):
    """A deterministic subset (e.g. for quick benchmarks or low-shot experiments).

    ``per_class`` draws a class-balanced subset when targets are class indices.
    """

    def __init__(self, source: Source, n: int | None = None, per_class: int | None = None, seed: int = 0):
        self.source = source
        rng = np.random.default_rng(seed)
        total = len(source)
        if per_class is not None:
            t = source.target_array()
            if t is None:
                t = np.array([source[i].target for i in range(total)])
            idx = []
            for c in np.unique(t):
                members = np.where(t == c)[0]
                idx.extend(rng.choice(members, min(per_class, len(members)), replace=False).tolist())
            self.idx = np.sort(np.array(idx))
        else:
            n = min(n or total, total)
            self.idx = np.sort(rng.choice(total, n, replace=False)) if n < total else np.arange(total)
        self.meta = source.meta
        self.n, self.per_class, self.seed = n, per_class, seed

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> Sample:
        return self.source[int(self.idx[i])]

    def fingerprint(self) -> dict[str, Any]:
        return {"type": "subset", "of": self.source.fingerprint(), "n": self.n, "per_class": self.per_class, "seed": self.seed}

    def target_array(self) -> np.ndarray | None:
        t = self.source.target_array()
        return None if t is None else t[self.idx]


class ShardSource(Source):
    """Contiguous shard ``index`` of ``count`` -- extract on several machines, then
    ``fmht store merge`` the shard stores (order is preserved)."""

    def __init__(self, source: Source, index: int, count: int):
        if not 0 <= index < count:
            raise ValueError(f"shard index {index} out of range for {count} shards")
        n = len(source)
        self.source, self.index, self.count = source, index, count
        self.start, self.stop = n * index // count, n * (index + 1) // count
        self.meta = source.meta

    def __len__(self) -> int:
        return self.stop - self.start

    def __getitem__(self, i: int) -> Sample:
        return self.source[self.start + i]

    def fingerprint(self) -> dict[str, Any]:
        return {"type": "shard", "of": self.source.fingerprint(), "index": self.index, "count": self.count}

    def target_array(self) -> np.ndarray | None:
        t = self.source.target_array()
        return None if t is None else t[self.start : self.stop]


class SegmentationFolderSource(Source):
    """``root/images/*.jpg`` + ``root/masks/*.png`` (same stem; pixel value = class, 255 = ignore).

    Masks are stored at ``mask_size`` x ``mask_size`` (nearest) after the same resize/center
    crop geometry as the backbone input, which keeps targets small enough to cache.
    """

    def __init__(self, root: str | Path, mask_size: int = 64, classes: list[str] | None = None):
        self.root = Path(root)
        imgs = sorted(p for p in (self.root / "images").iterdir() if p.suffix.lower() in IMG_EXT)
        masks = {p.stem: p for p in (self.root / "masks").iterdir()}
        self.items = [(p, masks[p.stem]) for p in imgs if p.stem in masks]
        self.mask_size = mask_size
        self.meta = {"task": "segmentation", "classes": classes}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Sample:
        ip, mp = self.items[i]
        im = _load_image(ip)
        with Image.open(mp) as m:
            m = m.convert("L")
            w, h = m.size
            s = min(w, h)
            m = m.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
            mask = np.asarray(m.resize((self.mask_size, self.mask_size), Image.NEAREST), dtype=np.int64)
        return Sample(ip.stem, im, mask)

    def fingerprint(self) -> dict[str, Any]:
        sig = [(a.name, a.stat().st_size, b.stat().st_size) for a, b in self.items]
        return {"type": "segfolder", "root": str(self.root.resolve()), "mask_size": self.mask_size, "files": stable_hash(sig)}


class DepthFolderSource(Source):
    """``root/images/*.jpg`` + ``root/depth/*.{npy,png,tif}`` (same stem) for dense regression.

    ``.npy`` maps are used as-is; 16-bit PNG/TIFF values are multiplied by ``depth_scale``
    (e.g. 1/1000 for millimetres -> metres; NYU / KITTI style). Zero / NaN = invalid. Maps are
    center-cropped like the image and resized (nearest) to ``map_size`` x ``map_size``.
    """

    def __init__(self, root: str | Path, map_size: int = 64, depth_scale: float = 1.0):
        self.root = Path(root)
        imgs = sorted(p for p in (self.root / "images").iterdir() if p.suffix.lower() in IMG_EXT)
        maps = {p.stem: p for p in (self.root / "depth").iterdir()}
        self.items = [(p, maps[p.stem]) for p in imgs if p.stem in maps]
        self.map_size, self.depth_scale = map_size, depth_scale
        self.meta = {"task": "depth"}

    def __len__(self) -> int:
        return len(self.items)

    def _map(self, path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            d = np.load(path).astype(np.float32)
        else:
            with Image.open(path) as m:
                d = np.asarray(m, dtype=np.float32) * self.depth_scale
        h, w = d.shape[:2]
        s = min(h, w)
        d = d[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
        idx = (np.arange(self.map_size) + 0.5) * s / self.map_size
        idx = np.minimum(idx.astype(np.int64), s - 1)
        return d[np.ix_(idx, idx)].astype(np.float32)

    def __getitem__(self, i: int) -> Sample:
        ip, dp = self.items[i]
        return Sample(ip.stem, _load_image(ip), self._map(dp))

    def fingerprint(self) -> dict[str, Any]:
        sig = [(a.name, a.stat().st_size, b.stat().st_size) for a, b in self.items]
        return {"type": "depthfolder", "root": str(self.root.resolve()), "map_size": self.map_size,
                "scale": self.depth_scale, "files": stable_hash(sig)}


# ---------------------------------------------------------------------- synthetic


SHAPES = ["circle", "square", "triangle", "cross"]
COLORS = [(230, 60, 60), (60, 180, 75), (60, 100, 230), (240, 200, 40)]


def _draw_shape(draw: ImageDraw.ImageDraw, kind: str, cx: float, cy: float, r: float, color: tuple[int, int, int]) -> None:
    if kind == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif kind == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif kind == "triangle":
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)
    else:
        w = r / 3
        draw.rectangle([cx - r, cy - w, cx + r, cy + w], fill=color)
        draw.rectangle([cx - w, cy - r, cx + w, cy + r], fill=color)


class SyntheticShapes(Source):
    """Classify the shape (4 classes) under random colour, position, size and background noise."""

    def __init__(self, n: int = 512, size: int = 96, seed: int = 0, split: str = "train"):
        self.n, self.size = n, size
        self.seed = seed + (0 if split == "train" else 10_000)
        self.meta = {"task": "classification", "classes": SHAPES}

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> Sample:
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        y = int(i % len(SHAPES))
        bg = rng.integers(0, 80, size=(self.size, self.size, 3), dtype=np.uint8)
        im = Image.fromarray(bg)
        r = rng.uniform(0.15, 0.3) * self.size
        cx, cy = rng.uniform(r, self.size - r, size=2)
        _draw_shape(ImageDraw.Draw(im), SHAPES[y], cx, cy, r, COLORS[rng.integers(len(COLORS))])
        return Sample(f"shapes/{self.seed}/{i}", im, y)

    def fingerprint(self) -> dict[str, Any]:
        return {"type": "synthetic-shapes", "n": self.n, "size": self.size, "seed": self.seed}

    def target_array(self) -> np.ndarray:
        return np.arange(self.n) % len(SHAPES)


GOAL_COLORS = {"red": (230, 50, 50), "green": (50, 200, 80), "yellow": (240, 210, 40), "white": (235, 235, 235)}


def make_reach_episodes(
    root: str | Path,
    n_episodes: int = 40,
    steps: int = 30,
    size: int = 96,
    seed: int = 0,
    dart_noise: float = 0.02,
    goals: int = 1,
) -> Path:
    """Write a toy visuomotor dataset: move a blue agent dot towards a red goal.

    Observation: RGB image. State: agent xy. Action: velocity (dx, dy). A policy must read the
    goal position from pixels -- ideal for checking a frozen-feature policy head end to end.
    ``dart_noise`` perturbs the *executed* action while the label stays the expert action
    (DART-style), so demonstrations include recovery from small mistakes; without it,
    behaviour cloning suffers from compounding errors in closed loop.

    With ``goals > 1`` every frame shows several coloured goals and each episode carries a
    language instruction (``"reach the green dot"``): the image alone is ambiguous, so this
    checks that a policy really conditions on the task (``task_onehot`` input).
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    names = list(GOAL_COLORS)[: max(1, goals)]
    for e in range(n_episodes):
        gpos = [rng.uniform(0.15, 0.85, 2) for _ in names]
        if len(names) > 1:  # keep goals apart so the instruction matters
            while min(np.linalg.norm(a - b) for i, a in enumerate(gpos) for b in gpos[i + 1 :]) < 0.3:
                gpos = [rng.uniform(0.15, 0.85, 2) for _ in names]
        which = int(rng.integers(len(names)))
        goal = gpos[which]
        pos = rng.uniform(0.15, 0.85, 2)
        imgs, acts, states = [], [], []
        for _ in range(steps):
            im = Image.new("RGB", (size, size), (25, 25, 25))
            d = ImageDraw.Draw(im)
            p, r = pos * size, size * 0.06
            for nm, gp in zip(names, gpos):
                g = gp * size
                d.ellipse([g[0] - r, g[1] - r, g[0] + r, g[1] + r], fill=GOAL_COLORS[nm])
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(50, 90, 240))
            delta = goal - pos
            act = np.clip(delta * 0.3, -0.05, 0.05) + rng.normal(0, 0.003, 2)
            imgs.append(np.asarray(im))
            acts.append(act)
            states.append(pos.copy())
            pos = np.clip(pos + act + rng.normal(0, dart_noise, 2), 0, 1)
        np.savez_compressed(
            root / f"episode_{e:04d}.npz",
            images=np.stack(imgs).astype(np.uint8),
            actions=np.stack(acts).astype(np.float32),
            state=np.stack(states).astype(np.float32),
            **({"task": np.array(f"reach the {names[which]} dot")} if len(names) > 1 else {}),
        )
    return root


# ---------------------------------------------------------------------- factory


def open_source(spec: str | Source, split: str = "train", **kwargs: Any) -> Source:
    if isinstance(spec, Source):
        return spec
    kind, sep, rest = spec.partition(":")
    if not sep or (len(kind) == 1 and Path(spec).exists()):  # bare path (or windows drive letter)
        p = Path(spec)
        if p.is_dir() and any(p.glob("*.npz")):
            return EpisodeSource(p, **kwargs)
        if p.suffix in (".csv", ".jsonl"):
            return ManifestSource(p, **kwargs)
        if (p / split).is_dir():
            return ImageFolderSource(p / split, **kwargs)
        return ImageFolderSource(p, **kwargs)
    if kind == "folder":
        p = Path(rest)
        return ImageFolderSource(p / split if (p / split).is_dir() else p, **kwargs)
    if kind in ("csv", "jsonl"):
        return ManifestSource(rest, **kwargs)
    if kind == "episodes":
        return EpisodeSource(rest, **kwargs)
    if kind == "lerobot":
        from .lerobot import LeRobotSource

        return LeRobotSource(rest, **kwargs)
    if kind == "seg":
        p = Path(rest)
        return SegmentationFolderSource(p / split if (p / split).is_dir() else p, **kwargs)
    if kind == "depth":
        p = Path(rest)
        return DepthFolderSource(p / split if (p / split).is_dir() else p, **kwargs)
    if kind == "tv":
        return TorchvisionSource(rest, split=split, **kwargs)
    if kind == "hf":
        return HFDatasetSource(rest, split=split, **kwargs)
    if kind == "synthetic":
        if rest == "shapes":
            n = kwargs.pop("n", 512 if split == "train" else 256)
            return SyntheticShapes(n=n, split=split, **kwargs)
        raise KeyError(f"unknown synthetic dataset {rest!r} (use synthetic:shapes or `fmht demo-data reach`)")
    raise KeyError(f"cannot parse data spec {spec!r}")
