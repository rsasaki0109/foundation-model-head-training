"""Build the data behind the instant playground on the project page (site/assets/play/).

1. ``cifar``: DINOv2-S features (CLS + mean patch, the same as ``fmht extract dinov2-s``) of
   50 CIFAR-10 test images per class, int8-quantised, plus a thumbnail sprite. The page
   trains heads on them in the browser with no model download.
2. ``robot``: closed-loop rollouts of a trained reach3d policy (examples/mujoco_reach3d.py)
   on random unseen scenes, every instruction, as JPEG frame strips. Not cherry-picked.

    python scripts/build_playground.py cifar --cifar-dir data/cifar-10-batches-py
    MUJOCO_GL=egl python scripts/build_playground.py robot runs/reach3d/mlp --scenes 8
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "site" / "assets" / "play"
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def build_cifar(cifar_dir: str, per_class: int, cols: int) -> None:
    import fmht
    from fmht.data import ArraySource

    with open(Path(cifar_dir) / "test_batch", "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    imgs = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.array(batch[b"labels"])
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.flatnonzero(labels == c), per_class, replace=False) for c in range(10)])
    rng.shuffle(pick)
    ims, ys = imgs[pick], labels[pick]
    st = fmht.extract("dinov2-s", ArraySource(list(ims), ys, {"task": "classification", "classes": CIFAR_CLASSES}),
                      OUT.parent.parent.parent / ".playground_cache" / "cifar", pool=["cls", "mean"],
                      num_workers=0, progress=False)
    feats = np.concatenate([st.load("cls").numpy(), st.load("mean").numpy()], 1).astype(np.float32)
    scale = np.abs(feats).max(0) / 127.0 + 1e-12
    q = np.clip(np.round(feats / scale), -127, 127).astype(np.int8)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cifar_feats.bin").write_bytes(q.tobytes())
    rows = int(np.ceil(len(ims) / cols))
    sprite = Image.new("RGB", (cols * 32, rows * 32))
    for i, im in enumerate(ims):
        sprite.paste(Image.fromarray(im), ((i % cols) * 32, (i // cols) * 32))
    sprite.save(OUT / "cifar_sprite.jpg", quality=88, optimize=True)
    meta = {"n": int(len(ims)), "dim": int(feats.shape[1]), "classes": CIFAR_CLASSES, "labels": ys.tolist(),
            "scale": [float(s) for s in scale], "sprite": {"cols": cols, "size": 32},
            "backbone": "dinov2-s", "pool": "cls+mean", "source": "CIFAR-10 test set"}
    (OUT / "cifar.json").write_text(json.dumps(meta))
    print(f"cifar: {len(ims)} images, {feats.shape[1]} dims -> {OUT}")


def build_robot(run_dir: str, scenes: int, seed: int, size: int, every: int, execute: int) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    from mujoco_reach3d import TOUCH, Reach3D, rollout

    from fmht.predict import PolicyRunner, Predictor

    env = Reach3D()
    runner = PolicyRunner(Predictor.load(run_dir), execute=execute)
    out = OUT / "robot"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"size": size, "every": every, "touch": TOUCH, "scenes": []}
    for k in range(scenes):
        sd = seed + k
        scene = {"seed": sd, "clips": []}
        for tgt in range(3):
            dist, frames, dists = rollout(runner, env, sd, tgt, record=size)
            keep = list(range(0, len(frames), every))
            if keep[-1] != len(frames) - 1:
                keep.append(len(frames) - 1)
            strip = Image.new("RGB", (size * len(keep), size))
            for j, i in enumerate(keep):
                strip.paste(Image.fromarray(frames[i]), (j * size, 0))
            name = f"s{k}_{env.names[tgt]}.jpg"
            strip.save(out / name, quality=72, optimize=True)
            scene["clips"].append({"instruction": env.instruction, "color": env.names[tgt], "file": f"robot/{name}",
                                   "frames": len(keep), "success": bool(dist < TOUCH), "final_distance": round(dist, 3),
                                   "distance": [round(dists[i], 3) for i in keep]})
            print(f"scene {k} ({sd}) {env.instruction}: {'touch' if dist < TOUCH else 'miss'} {dist:.3f}", flush=True)
        meta["scenes"].append(scene)
    (OUT / "robot.json").write_text(json.dumps(meta))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cifar")
    c.add_argument("--cifar-dir", required=True, help="cifar-10-batches-py directory")
    c.add_argument("--per-class", type=int, default=50)
    c.add_argument("--cols", type=int, default=25)
    r = sub.add_parser("robot")
    r.add_argument("run_dir")
    r.add_argument("--scenes", type=int, default=8)
    r.add_argument("--seed", type=int, default=300_000, help="first scene seed (not used in demos or evaluation)")
    r.add_argument("--size", type=int, default=176)
    r.add_argument("--every", type=int, default=2)
    r.add_argument("--execute", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "cifar":
        build_cifar(a.cifar_dir, a.per_class, a.cols)
    else:
        build_robot(a.run_dir, a.scenes, a.seed, a.size, a.every, a.execute)


if __name__ == "__main__":
    main()
