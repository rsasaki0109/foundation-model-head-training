"""Good-only inspection on VisA (CC BY 4.0): missed defects and false alarms per product.

curl -O https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
mkdir visa && tar xf VisA_20220922.tar -C visa
python scripts/bench_visa.py visa --products pcb4,chewinggum --out visa.json
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fmht.inspection import Inspector


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("visa", type=Path)
    ap.add_argument("--products", help="comma separated; default: all 12")
    ap.add_argument("--backbone", default="dinov2-s")
    ap.add_argument("--good", type=int, default=50, help="good photos used for fitting")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    with open(a.visa / "split_csv" / "1cls.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for c in a.products.split(",") if a.products else sorted({r["object"] for r in rows}):
        train = [a.visa / r["image"] for r in rows if r["object"] == c and r["split"] == "train"]
        test = [r for r in rows if r["object"] == c and r["split"] == "test"]
        pick = np.random.default_rng(0).permutation(len(train))[: a.good]
        ins = Inspector.fit([train[i] for i in pick], a.backbone, max_images=a.good, sigma=a.sigma)
        v = [ins.judge(a.visa / r["image"]) for r in test]
        s, bad = np.array([x.score for x in v]), np.array([r["label"] == "anomaly" for r in test])
        d = s[bad][:, None] - s[~bad][None]
        result[c] = {
            "auroc": float((d > 0).mean() + 0.5 * (d == 0).mean()),
            "missed": float((s[bad] <= ins.threshold).mean()),
            "false_alarm": float((s[~bad] > ins.threshold).mean()),
            "ms": float(np.median([x.ms for x in v])),
        }
        print(c, {k: round(x, 3) for k, x in result[c].items()}, flush=True)
    keys = ("auroc", "missed", "false_alarm", "ms")
    mean = {k: float(np.mean([r[k] for r in result.values()])) for k in keys}
    print("mean", {k: round(x, 3) for k, x in mean.items()})
    if a.out:
        cfg = {"backbone": a.backbone, "good": a.good, "sigma": a.sigma}
        a.out.write_text(json.dumps({"config": cfg, "products": result, "mean": mean}, indent=1) + "\n")


if __name__ == "__main__":
    main()
