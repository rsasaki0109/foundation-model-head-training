"""Closed-loop evaluation in a 3-D MuJoCo simulator: bimanual ALOHA cube transfer.

Heads are trained on cached DINOv2-S features of ``lerobot/aloha_sim_transfer_cube_scripted``
(50 scripted demos, top camera) and rolled out in ``gym_aloha/AlohaTransferCube-v0``. The
environment's reward is staged: 1 = right gripper touches the cube, 2 = lifted, 3 = left
gripper touches it while the right still holds it, 4 = transferred (success).

    pip install "foundation-model-head-training[hf,lerobot]" gym-aloha   # MUJOCO_GL=egl for headless
    fmht extract dinov2-s lerobot:lerobot/aloha_sim_transfer_cube_scripted --chunk 48 \\
        --pool cls,mean,patch --image-size 448 --out feats/tc32
    fmht store compress feats/tc32/train feats/tc32_pca --field patch=64
    MUJOCO_GL=egl python examples/aloha_closed_loop.py feats/tc32_pca --policies flow-kp

The cube is small in the top camera: at 224 px it covers less than one 14-px DINOv2 patch and
policies cannot localise it, so extract at 448 px (32x32 patch grid).
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import gym_aloha  # noqa: E402,F401  (registers the environments)
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import fmht  # noqa: E402
from fmht.predict import PolicyRunner, Predictor  # noqa: E402

POLICIES = {
    "mlp": dict(head="mlp", inputs=["cls", "mean", "state"], epochs=100),
    "flow": dict(head="flow", inputs=["cls", "mean", "state"], epochs=300, lr=1e-3),
    "mlp-kp": dict(head="mlp", inputs=["patch", "state"], epochs=100, head_kwargs={"keypoints": 32}),
    "flow-kp": dict(head="flow", inputs=["patch", "state"], epochs=300, lr=1e-3, head_kwargs={"keypoints": 32}),
}


def rollout(runner: PolicyRunner, seed: int, max_steps: int = 400, record: bool = False):
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", max_episode_steps=max_steps)
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed)
    runner.reset()
    best, frames, rewards = 0.0, [], []
    for _ in range(max_steps):
        img = obs["pixels"]["top"]
        if record:
            frames.append(img)
        action = runner.act(img, state=obs["agent_pos"])
        obs, reward, terminated, truncated, _ = env.step(np.asarray(action, np.float32))
        best = max(best, float(reward))
        rewards.append(float(reward))
        if terminated or truncated or best >= 4:
            break
    if record:
        frames.append(obs["pixels"]["top"])
        rewards.append(rewards[-1] if rewards else 0.0)
    env.close()
    return best, frames, rewards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store", help="feature store (patch-PCA store for *-kp policies)")
    ap.add_argument("--policies", default="flow-kp")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--execute", type=int, default=24)
    ap.add_argument("--sample", action="store_true", help="flow head: sampled chunks")
    ap.add_argument("--runs", default="runs/aloha")
    ap.add_argument("--out", default="aloha_closed_loop.json")
    args = ap.parse_args()

    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for name in args.policies.split(","):
        run_dir = f"{args.runs}/{name}"
        fit_s = 0.0
        if not os.path.exists(f"{run_dir}/head.safetensors"):
            r = fmht.train(fmht.FeatureStore.open(args.store), progress=False, out_dir=run_dir, **POLICIES[name])
            fit_s = r.timings["fit_s"]
        p = Predictor.load(run_dir)
        if args.sample:
            p.head.noise_scale = 1.0
        runner = PolicyRunner(p, execute=args.execute)
        t0 = time.time()
        best = []
        for s in range(args.episodes):
            b, _, _ = rollout(runner, s)
            best.append(b)
            print(f"  {name} seed {s}: max reward {b:.0f}", flush=True)
        key = name + ("-sample" if args.sample else "") + f"-x{args.execute}"
        results[key] = {
            "success_rate": float(np.mean(np.array(best) >= 4)),
            "stage_rates": {f">={k}": float(np.mean(np.array(best) >= k)) for k in (1, 2, 3, 4)},
            "fit_s": fit_s,
            "eval_s": time.time() - t0,
        }
        print(f"{key}: success {100 * results[key]['success_rate']:.0f}%  stages {results[key]['stage_rates']}",
              flush=True)
        json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
