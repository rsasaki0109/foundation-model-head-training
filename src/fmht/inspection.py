"""Visual inspection from good samples only: photos of good parts in, OK / NG out.

No defect photos and no training are needed. The patch features of the good images form
a memory bank; a patch of a new image that is far from everything in the bank is
suspicious (the idea of PatchCore and AnomalyDINO, on any frozen fmht backbone).

>>> from fmht.inspection import Inspector
>>> ins = Inspector.fit("photos/good")
>>> ins.save("runs/part-a")
>>> v = Inspector.load("runs/part-a").judge("new.jpg")
>>> v.ng, v.score, v.box
"""

from __future__ import annotations

import csv
import html
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from safetensors.torch import load_file, save_file

from .backbones import Backbone, load_backbone
from .backbones.base import _to_rgb
from .utils import read_json, resolve_device, write_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MIN_GOOD = 5
FORMAT = 2
MAX_CONFIRMED = 200  # every confirmed photo makes judging a little slower


def list_images(folder: str | Path) -> list[Path]:
    """Image files below ``folder``, sorted by path."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"not a folder: {root}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def load_image(item: Any) -> Image.Image:
    """Path / PIL / array -> RGB image, with the camera's EXIF rotation applied."""
    if isinstance(item, (str, Path)):
        with Image.open(item) as im:
            return _to_rgb(ImageOps.exif_transpose(im))
    return _to_rgb(item)


def image_score(maps: torch.Tensor, top: float = 0.005) -> torch.Tensor:
    """(N, P) patch distances -> (N,): mean of the most suspicious ``top`` share of patches."""
    k = max(1, round(maps.shape[1] * top))
    return maps.topk(k, dim=1).values.mean(1)


def find_part(feats: torch.Tensor, share: float = 0.1) -> torch.Tensor:
    """(N, P, D) features of good images -> (P,) mask of positions where the part appears.

    Splits patches into part and background on their first principal component (Otsu), and
    takes the side that is rare along the image border as the part. A position counts when
    the part covers it in at least ``share`` of the images, plus a margin of one patch.
    Returns the whole frame when no clear background surrounds the part (textures, close-ups).
    """
    n, p, d = feats.shape
    g = round(p**0.5)
    whole = torch.ones(p, dtype=torch.bool)
    if g * g != p or g < 4:
        return whole
    x = feats.reshape(-1, d).float()
    x = x - x.mean(0)
    pc = (x @ torch.linalg.eigh(x.T @ x)[1][:, -1]).cpu().numpy()
    hist, edges = np.histogram(pc, 256)
    mid = (edges[1:] + edges[:-1]) / 2
    w, m = np.cumsum(hist).astype(float), np.cumsum(hist * mid)
    between = (m[-1] * w / w[-1] - m) ** 2 / np.maximum(w * (w[-1] - w), 1e-9)
    between[-1] = 0
    part = torch.from_numpy(pc > mid[between.argmax()]).view(n, g, g)
    border = torch.ones(g, g, dtype=torch.bool)
    border[1:-1, 1:-1] = False
    if part[:, border].float().mean() > 0.5:
        part = ~part
    if part[:, border].float().mean() > 0.1:
        return whole
    area = (part.float().mean(0) >= share).float()
    area = F.max_pool2d(area[None, None], 3, 1, 1).flatten() > 0
    return area if area.float().mean() >= 0.02 else whole


@dataclass
class Verdict:
    """Result for one image. ``ratio`` is score / threshold, so NG means ratio > 1."""

    ng: bool
    score: float
    threshold: float
    heatmap: np.ndarray  # (grid, grid) patch distances
    box: tuple[float, float, float, float] | None  # most suspicious area, 0..1 (left, top, right, bottom)
    ms: float

    @property
    def ratio(self) -> float:
        return self.score / max(self.threshold, 1e-12)

    @property
    def label(self) -> str:
        return "NG" if self.ng else "OK"


class Inspector:
    def __init__(
        self,
        backbone: Backbone,
        bank: torch.Tensor,
        maps: torch.Tensor,
        area: torch.Tensor,
        config: dict[str, Any],
    ):
        self.backbone = backbone
        self.area = area.cpu()  # (P,) positions that are judged; the rest is background
        self.bank = bank
        self.maps = maps.cpu()  # (n_good, P) distance of each fitted photo to all *other* good photos
        self.config = config
        self.device = next(backbone.parameters()).device

    # ------------------------------------------------------------------ threshold
    @property
    def good_scores(self) -> torch.Tensor:
        return image_score(self.maps * self.area)

    @property
    def threshold(self) -> float:
        """Set from good images only: mean + ``sigma`` standard deviations of their held-out scores."""
        if self.config.get("threshold") is not None:
            return float(self.config["threshold"])
        return float(self.good_scores.mean() + self.config["sigma"] * self.good_scores.std())

    # ------------------------------------------------------------------ features
    @staticmethod
    def _features(backbone: Backbone, images: Sequence[Any], size: int) -> torch.Tensor:
        """Images -> (B, P, D) unit-length patch features. The whole frame is kept: no centre crop."""
        spec = backbone.spec
        mean = torch.tensor(spec.mean).view(3, 1, 1)
        std = torch.tensor(spec.std).view(3, 1, 1)
        px = []
        for im in images:
            arr = np.asarray(load_image(im).resize((size, size), Image.BICUBIC), dtype=np.uint8).copy()
            px.append((torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0) - mean) / std)
        device = next(backbone.parameters()).device
        with torch.inference_mode():
            out = backbone.forward_tokens(torch.stack(px).to(device), [spec.num_layers - 1])
            return F.normalize(out.hidden[-1][:, -out.num_patches :].float(), dim=-1)

    @staticmethod
    def _distance(feats: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        """(P, D) x (M, D) -> (P,) cosine distance to the nearest good patch."""
        return 1.0 - (feats @ bank.T).amax(1)

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(
        cls,
        good: str | Path | Sequence[Any],
        backbone: str | Backbone = "dinov2-s",
        image_size: int | None = None,
        max_images: int = 50,
        sigma: float = 1.0,
        whole_frame: bool = False,
        device: str = "auto",
        progress: Callable[[int, int], None] | None = None,
    ) -> Inspector:
        """Learn what good looks like.

        ``good`` is a folder or a list of images. Above ``max_images``, an evenly spaced
        selection is used. ``sigma`` sets strictness: lower catches more defects and
        raises more false alarms. The background around the part is found from the good
        images and ignored, unless ``whole_frame`` is set.
        """
        items: list[Any] = list(list_images(good)) if isinstance(good, (str, Path)) else list(good)
        if len(items) < MIN_GOOD:
            raise ValueError(f"need at least {MIN_GOOD} photos of good parts, got {len(items)}")
        if max_images < MIN_GOOD:
            raise ValueError(f"max_images must be at least {MIN_GOOD}")
        if len(items) > max_images:
            items = [items[i] for i in np.linspace(0, len(items) - 1, max_images).round().astype(int)]
        if isinstance(backbone, str):
            name = backbone
            image_size = image_size or (None if backbone == "toy-vit" else 448)
            backbone = load_backbone(backbone, image_size=image_size)
        else:
            name = backbone.spec.name
        backbone = backbone.to(resolve_device(device)).eval()
        size = int(image_size or backbone.spec.image_size)

        feats = []
        for i, im in enumerate(items):
            feats.append(cls._features(backbone, [im], size)[0])
            if progress:
                progress(i + 1, len(items))
        x = torch.stack(feats)  # (N, P, D)
        n, p, d = x.shape
        bank = x.reshape(n * p, d)
        maps = []
        for i in range(n):  # leave-one-out: score every good image as if it had never been seen
            sim = x[i] @ bank.T
            sim[:, i * p : (i + 1) * p] = -2.0
            maps.append(1.0 - sim.amax(1))
        config = {
            "format": FORMAT,
            "backbone": name,
            "image_size": size,
            "sigma": float(sigma),
            "threshold": None,
            "n_good": n,
            "n_confirmed": 0,
            "grid": round(p**0.5),
        }
        area = torch.ones(p, dtype=torch.bool) if whole_frame else find_part(x)
        return cls(backbone, bank, torch.stack(maps), area, config)

    # ------------------------------------------------------------------ judge
    def judge(self, image: Any) -> Verdict:
        t0 = time.perf_counter()
        feats = self._features(self.backbone, [image], self.config["image_size"])[0]
        dist = torch.zeros(len(feats))  # background positions stay 0 and cost nothing
        dist[self.area] = self._distance(feats[self.area.to(feats.device)], self.bank).cpu()
        score, thr, g = float(image_score(dist[None])[0]), self.threshold, self.config["grid"]
        heat = dist.view(g, g).numpy()
        box = None
        if score > thr:
            ys, xs = np.nonzero(heat >= max(thr, 0.6 * float(heat.max())))
            if len(ys):
                box = (xs.min() / g, ys.min() / g, (xs.max() + 1) / g, (ys.max() + 1) / g)
                box = tuple(float(v) for v in box)
        return Verdict(score > thr, score, thr, heat, box, 1000 * (time.perf_counter() - t0))

    # ------------------------------------------------------------------ learn from false alarms
    def add_good(self, image: Any) -> None:
        """Teach a photo that a person confirmed as good, usually a false alarm.

        Its patches join the memory. The threshold is recomputed from the photos given to
        ``fit`` only: confirmed photos are the unusual ones, and letting them set the
        threshold would raise it a little every time and let defects through.
        """
        if self.config["n_confirmed"] >= MAX_CONFIRMED:
            raise ValueError(
                f"{MAX_CONFIRMED} photos were already added: run fit again on recent good photos"
            )
        feats = self._features(self.backbone, [image], self.config["image_size"])[0]
        n, p = self.maps.shape
        dist = self._distance(self.bank[: n * p], feats).view(n, p).cpu()
        self.maps = torch.minimum(self.maps, dist)
        self.bank = torch.cat([self.bank, feats])
        self.config["n_confirmed"] += 1

    # ------------------------------------------------------------------ save / load
    def save(self, out: str | Path) -> Path:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "bank": self.bank.half().cpu().contiguous(),
                "maps": self.maps.contiguous(),
                "area": self.area.contiguous(),
            },
            str(out / "inspector.safetensors.tmp"),
        )
        os.replace(out / "inspector.safetensors.tmp", out / "inspector.safetensors")
        write_json(out / "inspector.json", self.config)
        return out

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> Inspector:
        path = Path(path)
        if not (path / "inspector.json").exists():
            raise FileNotFoundError(f"{path} is not an inspector (run `fmht inspect fit` first)")
        config = read_json(path / "inspector.json")
        if config.get("format") != FORMAT:
            raise ValueError(f"{path} was written by another fmht version: run `fmht inspect fit` again")
        t = load_file(str(path / "inspector.safetensors"))
        size = None if config["backbone"] == "toy-vit" else config["image_size"]
        dev = resolve_device(device)
        bb = load_backbone(config["backbone"], image_size=size).to(dev).eval()
        return cls(bb, t["bank"].float().to(dev), t["maps"], t["area"], config)


# ---------------------------------------------------------------------- pictures


def draw_overlay(image: Any, verdict: Verdict, max_side: int = 640) -> Image.Image:
    """The photo with suspicious areas tinted red and the worst area boxed."""
    im = load_image(image)
    im.thumbnail((max_side, max_side))
    lo, hi = 0.5 * verdict.threshold, 2.0 * verdict.threshold
    alpha = np.clip((verdict.heatmap - lo) / max(hi - lo, 1e-12), 0, 1) * 170
    mask = Image.fromarray(alpha.astype(np.uint8)).resize(im.size, Image.BILINEAR)
    out = Image.composite(Image.new("RGB", im.size, (230, 30, 30)), im, mask)
    if verdict.box:
        w, h = im.size
        x0, y0, x1, y1 = verdict.box
        ImageDraw.Draw(out).rectangle(
            (x0 * w, y0 * h, x1 * w - 1, y1 * h - 1), outline=(255, 220, 0), width=3
        )
    return out


def draw_area(image: Any, ins: Inspector, max_side: int = 640) -> Image.Image:
    """A good photo with the ignored background darkened, to check what will be judged."""
    im = load_image(image)
    im.thumbnail((max_side, max_side))
    g = ins.config["grid"]
    mask = Image.fromarray((ins.area.view(g, g).numpy() * 255).astype(np.uint8)).resize(
        im.size, Image.NEAREST
    )
    return Image.composite(im, im.point(lambda v: v // 4), mask)


# ---------------------------------------------------------------------- folders

FIELDS = ["time", "file", "result", "score", "threshold", "ratio", "ms"]


class ResultLog:
    """``results.csv`` + overlay pictures of NG parts + ``report.html`` in one folder.

    Moving a picture from ``ng/`` to ``confirmed_good/`` says "this part is good".
    """

    def __init__(self, out: str | Path):
        self.out = Path(out)
        (self.out / "ng").mkdir(parents=True, exist_ok=True)
        (self.out / "confirmed_good").mkdir(exist_ok=True)
        self.feedback_csv = self.out / "feedback.csv"
        self.feedback: dict[str, str] = {}  # picture -> outcome
        if self.feedback_csv.exists():
            with open(self.feedback_csv, newline="", encoding="utf-8-sig") as f:
                self.feedback = {x["picture"]: x["outcome"] for x in csv.DictReader(f)}
        self.csv = self.out / "results.csv"
        self.rows: list[dict[str, str]] = []
        if self.csv.exists():  # resume: a restart must not lose or repeat work
            with open(self.csv, newline="", encoding="utf-8-sig") as f:
                self.rows = list(csv.DictReader(f))
        else:
            with open(
                self.csv, "w", newline="", encoding="utf-8-sig"
            ) as f:  # BOM: Excel reads Japanese names
                csv.writer(f).writerow(FIELDS)
        self.seen = {r["file"] for r in self.rows}

    def add(self, name: str, image: Any, v: Verdict | None) -> None:
        """Record a verdict; ``None`` marks an image that could not be read."""
        row = dict.fromkeys(FIELDS, "")
        row.update(time=time.strftime("%Y-%m-%d %H:%M:%S"), file=name, result="ERROR")
        if v is not None:
            row.update(
                result=v.label,
                score=f"{v.score:.4f}",
                threshold=f"{v.threshold:.4f}",
                ratio=f"{v.ratio:.2f}",
                ms=f"{v.ms:.0f}",
            )
            if v.ng:
                draw_overlay(image, v).save(self.out / "ng" / self._picture(name), quality=88)
        with open(self.csv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        self.rows.append(row)
        self.seen.add(name)

    def new_feedback(self) -> list[tuple[str, str | None]]:
        """(picture, original file) moved to ``confirmed_good/`` and not handled yet."""
        names = {self._picture(r["file"]): r["file"] for r in self.rows if r["result"] == "NG"}
        found = [p.name for p in list_images(self.out / "confirmed_good")]
        return [(n, names.get(n)) for n in found if n not in self.feedback]

    def add_feedback(self, picture: str, outcome: str, threshold: float) -> None:
        new = not self.feedback_csv.exists()
        with open(self.feedback_csv, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "picture", "outcome", "threshold"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), picture, outcome, f"{threshold:.4f}"])
        self.feedback[picture] = outcome

    @staticmethod
    def _picture(name: str) -> str:
        return name.replace("/", "__").replace("\\", "__") + ".jpg"

    def counts(self) -> dict[str, int]:
        return {k: sum(r["result"] == k for r in self.rows) for k in ("OK", "NG", "ERROR")}

    def write_report(self) -> Path:
        from urllib.parse import quote

        c = self.counts()
        cards, confirmed = "", 0
        for r in reversed(self.rows):
            if r["result"] != "NG":
                continue
            pic = self._picture(r["file"])
            ok = (self.out / "confirmed_good" / pic).exists()
            confirmed += ok
            cards += (
                f'<figure><img loading="lazy" src="{"confirmed_good" if ok else "ng"}/{quote(pic)}" alt="">'
                f"<figcaption><b>{html.escape(r['file'])}</b><br>{html.escape(r['time'])} · "
                f"×{html.escape(r['ratio'])}{'<br>confirmed good / 良品と確認済み' if ok else ''}</figcaption></figure>"
            )
        errors = "".join(f"<li>{html.escape(r['file'])}</li>" for r in self.rows if r["result"] == "ERROR")
        page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Inspection report / 検査レポート</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:24px;color:#1c2430}}
.n{{display:flex;gap:32px;margin:12px 0 24px}}.n b{{display:block;font-size:32px}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px}}
figure{{margin:0;border:1px solid #d5dae1;border-radius:8px;overflow:hidden}}img{{width:100%;display:block}}
figcaption{{padding:8px 10px;overflow-wrap:anywhere}}</style>
<h1>Inspection report / 検査レポート</h1>
<div class="n"><div>Inspected / 検査数<b>{len(self.rows)}</b></div><div>OK / 良品<b>{c["OK"]}</b></div>
<div>NG / 不良の疑い<b>{c["NG"]}</b></div>
<div>Of these, confirmed good / うち良品と確認<b>{confirmed}</b></div><div>Unreadable / 読込失敗<b>{c["ERROR"]}</b></div></div>
<p>×: score relative to the threshold / しきい値に対する倍率。<a href="results.csv">results.csv</a></p>
<p>False alarm? Move its picture from <code>ng</code> to <code>confirmed_good</code>.
/ 良品なのに NG になったら、<code>ng</code> の画像を <code>confirmed_good</code> へ移してください。</p>
<main>{cards}</main>{"<h2>Unreadable / 読込失敗</h2><ul>" + errors + "</ul>" if errors else ""}
"""
        tmp = self.out / "report.html.tmp"
        tmp.write_text(page, encoding="utf-8")
        os.replace(tmp, self.out / "report.html")
        return self.out / "report.html"


def learn_feedback(
    ins: Inspector,
    log: ResultLog,
    root: Path,
    model_dir: str | Path | None = None,
    on_feedback: Callable[[str, str], None] | None = None,
) -> int:
    """Teach the originals of all pictures moved to ``confirmed_good/``. Returns how many were new."""
    new = log.new_feedback()
    for picture, name in new:
        if name is None:  # never learn from an unknown picture: it may be an overlay or another part
            outcome = "ignored: not an NG picture of this folder"
        else:
            try:
                ins.add_good(load_image(root / name))
            except ValueError as e:
                outcome = f"ignored: {e}"
            except OSError:
                outcome = "ignored: original photo is missing or unreadable"
            else:
                outcome = "learned"
                if model_dir is not None:
                    ins.save(model_dir)
        log.add_feedback(picture, outcome, ins.threshold)
        if on_feedback:
            on_feedback(picture, outcome)
    return len(new)


def inspect_folder(
    ins: Inspector,
    folder: str | Path,
    out: str | Path,
    watch: bool = False,
    interval: float = 0.5,
    on_result: Callable[[str, Verdict | None], None] | None = None,
    stop: Callable[[], bool] | None = None,
    model_dir: str | Path | None = None,
    on_feedback: Callable[[str, str], None] | None = None,
) -> ResultLog:
    """Judge every image in ``folder`` once; with ``watch`` keep judging new ones as they arrive.

    Files already in ``results.csv`` are skipped, so a restart continues where it stopped.
    An unreadable image is reported as ERROR, never as OK.

    Pictures moved from ``out/ng`` to ``out/confirmed_good`` are learned as good before the next
    photo is judged; ``model_dir`` is where the updated inspector is saved.
    """
    root, log = Path(folder), ResultLog(out)
    out_abs = log.out.resolve()
    sizes: dict[Path, tuple[int, int]] = {}
    while True:
        learned = learn_feedback(ins, log, root, model_dir, on_feedback)
        todo = [
            p
            for p in list_images(root)
            if p.relative_to(root).as_posix() not in log.seen and out_abs not in p.resolve().parents
        ]
        done = 0
        for p in todo:
            if watch:  # judge a file only when it stopped changing: cameras write slowly
                try:
                    st = p.stat()
                except FileNotFoundError:
                    continue
                if sizes.get(p) != (st.st_size, st.st_mtime_ns):
                    sizes[p] = (st.st_size, st.st_mtime_ns)
                    continue
                sizes.pop(p)
            name = p.relative_to(root).as_posix()
            try:
                im = load_image(p)
            except Exception:  # truncated or foreign file: a person must look at it
                im, v = None, None
            else:
                v = ins.judge(im)
            log.add(name, im, v)
            done += 1
            if on_result:
                on_result(name, v)
        if done or learned or not watch:
            log.write_report()
        if not watch or (stop and stop()):
            return log
        time.sleep(interval)


def acceptance(ins: Inspector, good: Iterable[Any], bad: Iterable[Any]) -> dict[str, Any]:
    """Missed defects and false alarms on labelled images that were *not* used in ``fit``."""
    g = np.array([ins.judge(x).score for x in good])
    b = np.array([ins.judge(x).score for x in bad])
    if not len(g) or not len(b):
        raise ValueError("need at least one good and one defective image")
    thr = ins.threshold
    auroc = float(((b[:, None] > g[None]) + 0.5 * (b[:, None] == g[None])).mean())
    return {
        "threshold": thr,
        "good": len(g),
        "bad": len(b),
        "false_alarms": int((g > thr).sum()),
        "missed": int((b <= thr).sum()),
        "auroc": auroc,
    }
