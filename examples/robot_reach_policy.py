"""Visuomotor behaviour cloning on frozen features, then closed-loop rollout.

A blue dot must move to a red goal; the goal position is only visible in pixels.
    python examples/robot_reach_policy.py dinov2-s
"""

import sys

import numpy as np
from PIL import Image, ImageDraw

import fmht
from fmht.data import make_reach_episodes
from fmht.predict import PolicyRunner

backbone = sys.argv[1] if len(sys.argv) > 1 else "toy-vit"
root = make_reach_episodes("data/reach", n_episodes=60, steps=30)

store = fmht.extract(backbone, f"episodes:{root}", pool=["cls", "mean", "patch"], patch_grid=4)
for head, kw in [("ridge", {}), ("mlp", {"epochs": 60, "history": 2}), ("ep", {"epochs": 60, "lr": 3e-3})]:
    r = fmht.train(store, head=head, progress=False, out_dir=f"runs/reach-{backbone}-{head}", **kw)
    print(f"{head:6s} held-out-episode action MAE={r.metrics['val_action_mae']:.4f}  fit={r.timings['fit_s']:.1f}s")

# closed-loop evaluation in the toy environment
runner = PolicyRunner(fmht.Predictor.load(f"runs/reach-{backbone}-mlp"), execute=4)
rng = np.random.default_rng(123)
final = []
for _ in range(10):
    goal, pos = rng.uniform(0.15, 0.85, 2), rng.uniform(0.15, 0.85, 2)
    runner.reset()
    for _ in range(30):
        im = Image.new("RGB", (96, 96), (25, 25, 25))
        d = ImageDraw.Draw(im)
        for c, col in ((goal, (230, 50, 50)), (pos, (50, 90, 240))):
            x, y, r = c[0] * 96, c[1] * 96, 96 * 0.06
            d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        pos = np.clip(pos + runner.act(im, state=pos), 0, 1)
    final.append(np.linalg.norm(goal - pos))
print(f"closed-loop final distance to goal: {np.mean(final):.3f} (start ~0.35 on average)")
print("latency:", runner.p.latency())
