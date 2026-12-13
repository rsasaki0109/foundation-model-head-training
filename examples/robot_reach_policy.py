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
root = make_reach_episodes("data/reach_dart", n_episodes=100, steps=30, dart_noise=0.03)

# The goal is a small dot, so spatial (patch-token) information matters: keep an 8x8 grid.
store = fmht.extract(
    backbone, f"episodes:{root}", pool=["cls", "mean", "patch"], patch_grid=8, augment="light"
)
results = {}
for head, kw in [
    ("ridge", {"inputs": ["cls", "mean", "state"]}),
    ("mlp", {"epochs": 60, "history": 2, "inputs": ["cls", "mean", "state"]}),
    ("attentive", {"epochs": 80, "lr": 1e-3}),  # cross-attends to patch tokens (+ state)
]:
    r = fmht.train(store, head=head, progress=False, out_dir=f"runs/reach-{backbone}-{head}", **kw)
    results[head] = r.metrics["val_action_mae"]
    print(f"{head:9s} held-out-episode action MAE={results[head]:.4f}  fit={r.timings['fit_s']:.1f}s")

# closed-loop evaluation in the toy environment with the best head
best = min(results, key=results.get)
runner = PolicyRunner(fmht.Predictor.load(f"runs/reach-{backbone}-{best}"), execute=4)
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
print(f"[{best}] closed-loop final distance to goal: {np.mean(final):.3f} (random start: ~0.35)")
print("latency:", runner.p.latency())
