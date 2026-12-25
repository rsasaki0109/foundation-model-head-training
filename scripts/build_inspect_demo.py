"""Record real `fmht inspect` results for the demo page (site/inspect.html).

    python scripts/build_inspect_demo.py pcb4  visa/                    # VisA, see scripts/bench_visa.py
    python scripts/build_inspect_demo.py wire  Insulated_wire_dataset/  # zenodo.org/records/16686806
    python scripts/build_inspect_demo.py coin  dataset_public_manufacturing_defects/  # .../18773634
    python scripts/build_inspect_demo.py sheet sheet/                   # zenodo.org/records/18731788

Every test photo is judged once with the default settings. The photos shown on the page are a
random draw (seed 0) of 14 good and 8 defective ones, mistakes included.
"""

import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from fmht.inspection import Inspector, load_image

OUT = Path(__file__).parents[1] / "site" / "assets" / "inspect"
SHOW_GOOD, SHOW_BAD, SIDE = 14, 8, 520


def split(kind: str, root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """-> 50 photos to learn from, good test photos, defective test photos"""
    rng = np.random.default_rng(0)
    files = lambda d: sorted(p for p in (root / d).iterdir() if p.is_file())  # noqa: E731
    if kind == "sheet":  # one camera; good photos to learn from are spread over the session
        good = [p for p in files("ok") if p.name.endswith("724.png")]
        idx = set(np.linspace(0, len(good) - 1, 50).round().astype(int).tolist())
        rest = [p for i, p in enumerate(good) if i not in idx]
        return (
            [good[i] for i in sorted(idx)],
            rest,
            [p for p in files("broken") if p.name.endswith("724.png")],
        )
    if kind == "wire":
        train, good = files("train/PatchCore"), files("test/good")
        bad = files("test/cut_strands") + files("test/pulled_strands")
    elif kind == "coin":
        train, good, bad = files("train/good"), files("test/good"), files("test/bad")
    else:
        with open(root / "split_csv" / "1cls.csv", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["object"] == kind]
        train = [root / r["image"] for r in rows if r["split"] == "train"]
        good = [root / r["image"] for r in rows if r["split"] == "test" and r["label"] == "normal"]
        bad = [root / r["image"] for r in rows if r["split"] == "test" and r["label"] == "anomaly"]
    return [train[i] for i in rng.permutation(len(train))[:50]], good, bad


def picture(src: Path, dst: Path, side: int, kind: str) -> None:
    im = load_image(src)
    if kind == "sheet":  # nearly black photos: brightened for display only
        im = im.point(lambda v: round(255 * (v / 255) ** 0.55))
    if kind == "wire":  # tall photos: shown lying down, heatmap too
        im = im.transpose(Image.ROTATE_90)
    im.thumbnail((side, side), Image.LANCZOS)
    im.save(dst, quality=78, optimize=True)


def main() -> None:
    kind, root = sys.argv[1], Path(sys.argv[2])
    fit, good, bad = split(kind, root)
    ins = Inspector.fit(fit)
    scores = {True: [], False: []}
    heat = {}
    for p, is_bad in [(p, False) for p in good] + [(p, True) for p in bad]:
        v = ins.judge(p)
        scores[is_bad].append(round(v.score, 5))
        heat[p] = v
    rng = np.random.default_rng(0)
    pick = [(good[i], False) for i in rng.permutation(len(good))[:SHOW_GOOD]]
    pick += [(bad[i], True) for i in rng.permutation(len(bad))[:SHOW_BAD]]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    out = OUT / kind
    out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(fit[:: len(fit) // 12][:12]):
        picture(p, out / f"good{i:02d}.jpg", 160, kind)
    items = []
    for i, (p, is_bad) in enumerate(pick):
        picture(p, out / f"{i:02d}.jpg", SIDE, kind)
        q = np.clip(heat[p].heatmap * 255, 0, 255).round().astype(np.uint8)  # cosine distance, 0..1
        if kind == "wire":
            q = np.rot90(q).copy()
        items.append({"bad": is_bad, "score": round(heat[p].score, 5), "heat": base64.b64encode(q).decode()})
    s = ins.good_scores
    data = {
        "mean": float(s.mean()),
        "std": float(s.std()),
        "grid": ins.config["grid"],
        "items": items,
        "good": scores[False],
        "bad": scores[True],
    }
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    t = ins.threshold
    print(
        kind,
        "missed",
        sum(x <= t for x in scores[True]),
        len(bad),
        "false",
        sum(x > t for x in scores[False]),
        len(good),
    )


if __name__ == "__main__":
    main()
