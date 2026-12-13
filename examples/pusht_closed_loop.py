"""Closed-loop evaluation of frozen-feature policies in the PushT simulator.

Offline action error says little about whether a policy can actually push the T into its
goal. This script trains heads on cached DINOv2-S features of ``lerobot/pusht`` and rolls
them out in ``gym-pusht`` with the protocol used by Diffusion Policy / LeRobot: the same
initial states for every policy (seeds 0..N-1), at most 300 steps, a 16-step action chunk
of which the first ``--execute`` steps are run before re-planning. Reported: success rate
(coverage > 95%) and average max coverage.

    pip install "foundation-model-head-training[hf,lerobot]" gym-pusht
    fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --pool cls,mean,patch --patch-grid 4 --out feats/pusht
    python examples/pusht_closed_loop.py feats/pusht/train --episodes 50

    # keypoint policies on the full 16x16 patch grid, PCA-compressed
    fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --pool cls,mean,patch --out feats/pusht16
    fmht store compress feats/pusht16/train feats/pusht16_pca/train --field patch=64
    python examples/pusht_closed_loop.py feats/pusht/train --spatial-store feats/pusht16_pca/train \
        --policies flow-kp,flow-kp-sample,mlp-kp --execute 16
"""

from __future__ import annotations

import argparse
import json
import os
import time

import gym_pusht  # noqa: F401  (registers the environment)
import gymnasium as gym
import numpy as np

import fmht
from fmht.predict import PolicyRunner, Predictor

POLICIES = {
    "state-ridge": dict(head="ridge", inputs=["state"]),
    "ridge": dict(head="ridge", inputs=["cls", "mean", "state"]),
    "mlp": dict(head="mlp", inputs=["cls", "mean", "state"], epochs=100),
    "mlp-hist2": dict(head="mlp", inputs=["cls", "mean", "state"], epochs=100, history=2),
    "ep": dict(head="ep", inputs=["patch", "state"], epochs=100),
    "flow": dict(head="flow", inputs=["cls", "mean", "state"], epochs=300, lr=1e-3),
    # spatial-softmax keypoints from a fine patch grid (extract without --patch-grid, then
    # `fmht store compress ... --field patch=64`); pass that store with --spatial-store
    "mlp-kp": dict(head="mlp", inputs=["patch", "state"], epochs=100, head_kwargs={"keypoints": 32}),
    "flow-kp": dict(head="flow", inputs=["patch", "state"], epochs=300, lr=1e-3, head_kwargs={"keypoints": 32}),
}
SPATIAL = {"mlp-kp", "flow-kp"}
# stage 2: LoRA on DINOv2 blocks 8-11, initialised from the cached-feature run named here; needs
# `fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --pool tokens --layers 7` (--tokens-store)
LORA = {"flow-kp-lora": "flow-kp"}


def rollout(runner: PolicyRunner | None, seed: int, max_steps: int = 300) -> tuple[float, bool]:
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    obs, _ = env.reset(seed=seed)
    if runner is not None:
        runner.reset()
    best = 0.0
    for _ in range(max_steps):
        action = obs["agent_pos"] if runner is None else runner.act(obs["pixels"], state=obs["agent_pos"])
        obs, _, terminated, truncated, info = env.step(np.asarray(action, np.float32))
        best = max(best, float(info["coverage"]))
        if terminated or truncated:
            break
    env.close()
    return best, best > 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--policies", default="stay,state-ridge,ridge,mlp,mlp-hist2,ep,flow,flow-sample")
    ap.add_argument("--spatial-store", default=None, help="fine-grid (PCA) patch store for *-kp policies")
    ap.add_argument("--tokens-store", default=None, help="layer-7 token store for *-lora policies")
    ap.add_argument("--lora-epochs", type=int, default=2)
    ap.add_argument("--runs", default="runs/pusht")
    ap.add_argument("--out", default="pusht_closed_loop.json")
    args = ap.parse_args()

    store = fmht.FeatureStore.open(args.store)
    spatial = fmht.FeatureStore.open(args.spatial_store) if args.spatial_store else None
    results = {}
    for name in args.policies.split(","):
        fit_s, offline = 0.0, {}
        if name == "stay":  # do nothing: the coverage the initial state already has
            runner = None
        else:
            base = name.removesuffix("-sample")
            run_dir = f"{args.runs}/{base}"
            if base in LORA:
                if not os.path.exists(f"{run_dir}/lora.safetensors"):
                    if args.tokens_store is None:
                        raise SystemExit(f"{base} needs --tokens-store")
                    from fmht.finetune import finetune

                    m = finetune(f"{args.runs}/{LORA[base]}", args.tokens_store, run_dir, epochs=args.lora_epochs)
                    fit_s = m["timings"]["fit_s"]
                mpath = f"{run_dir}/metrics.json"  # per-epoch checkpoints (save_epochs) have none
                offline = json.load(open(mpath))["after"] if os.path.exists(mpath) else {}
            else:
                if not os.path.exists(f"{run_dir}/head.safetensors"):
                    if base in SPATIAL and spatial is None:
                        raise SystemExit(f"{base} needs --spatial-store")
                    r = fmht.train(spatial if base in SPATIAL else store, progress=False, out_dir=run_dir,
                                   **POLICIES[base])
                    fit_s = r.timings["fit_s"]
                offline = json.load(open(f"{run_dir}/metrics.json"))["metrics"]
            p = Predictor.load(run_dir)
            if name.endswith("-sample"):  # flow head: stochastic samples instead of the noise-free path
                p.head.noise_scale = 1.0
            runner = PolicyRunner(p, execute=args.execute)
        t0 = time.time()
        cov, succ = zip(*(rollout(runner, s) for s in range(args.episodes)))
        results[name] = {
            "success_rate": float(np.mean(succ)),
            "avg_max_coverage": float(np.mean(cov)),
            "val_action_mae": offline.get("val_action_mae"),
            "val_chunk_mae": offline.get("val_chunk_mae"),
            "fit_s": fit_s,
            "eval_s": time.time() - t0,
        }
        r = results[name]
        print(
            f"{name:12s} success {100 * r['success_rate']:5.1f}%  avg max coverage {r['avg_max_coverage']:.3f}"
            f"  (offline chunk MAE {r['val_chunk_mae'] or float('nan'):.1f}, eval {r['eval_s']:.0f}s)",
            flush=True,
        )
        json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
