"""Behaviour cloning on a LeRobot dataset from frozen foundation-model features (CPU).

    pip install "foundation-model-head-training[hf,lerobot]"
    python examples/lerobot_policy.py lerobot/pusht dinov2-s

Any LeRobot v3.0 / v2.x dataset on the Hub (or a local copy) works. For multi-camera
datasets pick one with ``camera=...`` or extract each camera and fuse the stores.
"""

import sys

import numpy as np

import fmht
from fmht.train.trainer import split_indices

repo = sys.argv[1] if len(sys.argv) > 1 else "lerobot/pusht"
backbone = sys.argv[2] if len(sys.argv) > 2 else "dinov2-s"

src = fmht.open_source(f"lerobot:{repo}", chunk=16)
print(src.meta["cameras"], src.meta["tasks"][:3], len(src), "frames")

store = fmht.extract(backbone, src, pool=["cls", "mean", "patch"], patch_grid=4)

# Baselines that need no learning, to judge the heads against
acts, state = store.targets(), store.extra("state")
_, val_idx = split_indices(store, 0.1, 0)  # the same held-out episodes fmht.train uses
print("baseline  mean action      MAE:", np.abs(acts[val_idx, 0] - acts[:, 0].mean(0)).mean())
if acts.shape[-1] == state.shape[-1]:  # absolute position actions (e.g. PushT)
    print("baseline  action = state   MAE:", np.abs(acts[val_idx, 0] - state[val_idx]).mean())

for head, kw in [
    ("ridge", {}),
    ("mlp", {"epochs": 40, "history": 2, "feature_aug": {"noise": 0.05}}),
]:
    r = fmht.train(store, head=head, progress=False, out_dir=f"runs/{repo.replace('/', '_')}-{head}", **kw)
    print(
        f"{head:6s} held-out-episode action MAE={r.metrics['val_action_mae']:.3f}  fit={r.timings['fit_s']:.1f}s"
    )
