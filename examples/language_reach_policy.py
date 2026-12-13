"""Language-conditioned behaviour cloning on frozen features, with a closed-loop test.

Two goals (red and green) are always visible; each episode's instruction says which one to
reach. From pixels alone the task is ambiguous: a policy without the instruction picks a goal
at random or stops in between. With ``task_onehot`` (added automatically when the data has
several instructions) linear heads cross the features with the instruction (one shared plus
one per-instruction readout) and MLP heads use FiLM, so the same frozen features solve both.

    python examples/language_reach_policy.py dinov2-s
"""

import sys

import numpy as np
from PIL import Image, ImageDraw

import fmht
from fmht.data import GOAL_COLORS, EpisodeSource, make_reach_episodes
from fmht.predict import PolicyRunner

backbone = sys.argv[1] if len(sys.argv) > 1 else "toy-vit"
root = make_reach_episodes("data/reach_lang", n_episodes=160, steps=30, dart_noise=0.03, goals=2)
store = fmht.extract(backbone, EpisodeSource(root, chunk=8), pool=["cls", "mean", "patch"], patch_grid=8)
print("instructions:", store.meta["dataset"]["meta"]["tasks"])

variants = {
    "with instruction": ("lang", {"inputs": ["cls", "mean", "state", "task_onehot"]}),
    "without instruction": ("blind", {"inputs": ["cls", "mean", "state"]}),
}
runs = {}
for name, (tag, kw) in variants.items():
    r = fmht.train(store, head="ridge", progress=False, out_dir=f"runs/reach-{tag}-{backbone}", **kw)
    runs[name] = r.run_dir
    print(f"{name:20s} held-out action MAE={r.metrics['val_action_mae']:.4f}  fit={r.timings['fit_s']:.1f}s")


def render(goals, pos, size=96):
    im = Image.new("RGB", (size, size), (25, 25, 25))
    d = ImageDraw.Draw(im)
    r = size * 0.06
    for (nm, g) in goals.items():
        d.ellipse([g[0] * size - r, g[1] * size - r, g[0] * size + r, g[1] * size + r], fill=GOAL_COLORS[nm])
    d.ellipse([pos[0] * size - r, pos[1] * size - r, pos[0] * size + r, pos[1] * size + r], fill=(50, 90, 240))
    return im


rng = np.random.default_rng(7)
trials = []
for _ in range(12):
    while True:
        goals = {"red": rng.uniform(0.15, 0.85, 2), "green": rng.uniform(0.15, 0.85, 2)}
        if np.linalg.norm(goals["red"] - goals["green"]) > 0.3:
            break
    trials.append((goals, rng.uniform(0.15, 0.85, 2), ["red", "green"][int(rng.integers(2))]))

for name, run_dir in runs.items():
    runner = PolicyRunner(fmht.Predictor.load(run_dir), execute=4)
    final, success, wrong = [], 0, 0
    for goals, start, which in trials:
        runner.reset()
        pos = start.copy()
        task = f"reach the {which} dot"
        for _ in range(30):
            a = runner.act(render(goals, pos), state=pos, task=task if "with " in name else None)
            pos = np.clip(pos + a, 0, 1)
        dist = np.linalg.norm(goals[which] - pos)
        final.append(dist)
        success += dist < 0.08
        wrong += np.linalg.norm(goals["green" if which == "red" else "red"] - pos) < 0.08
    print(f"{name:20s} closed loop: final distance {np.mean(final):.3f}, "
          f"reached the instructed goal {success}/{len(trials)}, the other goal {wrong}/{len(trials)}")
