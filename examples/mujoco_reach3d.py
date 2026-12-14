"""A 3-D MuJoCo task for language-conditioned policies on frozen features.

A 3-joint arm stands on a table with a red, a green and a blue ball at random places. The
instruction ("touch the green ball") names one of them. The arm has to touch that ball, using
only the camera image, its joint angles and the instruction. A scripted expert (IK plus a
speed-limited joint controller, with DART noise) records the demonstrations.

    pip install mujoco                        # MUJOCO_GL=egl for headless rendering
    python examples/mujoco_reach3d.py demos data/reach3d --episodes 200
    fmht extract dinov2-s episodes:data/reach3d --chunk 8 --pool cls,mean,patch --patch-grid 4 --out feats/reach3d
    python examples/mujoco_reach3d.py eval feats/reach3d --policies ridge,mlp --episodes 50
    python examples/mujoco_reach3d.py hero runs/reach3d/mlp --out docs/assets/hero.gif
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"red": (0.9, 0.15, 0.15), "green": (0.15, 0.75, 0.25), "blue": (0.2, 0.35, 0.95)}
STEPS, SUBSTEPS, MAX_DQ, TOUCH = 50, 25, 0.08, 0.045
TABLE_Z = 0.0

XML = """
<mujoco model="reach3d">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/><quality shadowsize="4096"/>
          <global offwidth="960" offheight="960"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.65 0.8" rgb2="0.12 0.14 0.2" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" rgb2="0.74 0.74 0.72" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="6 6" reflectance="0.02"/>
    <material name="arm" rgba="0.92 0.92 0.94 1" specular="0.6" shininess="0.6"/>
    <material name="joint" rgba="0.25 0.27 0.32 1"/>
  </asset>
  <worldbody>
    <light pos="0.4 -0.6 1.6" dir="-0.2 0.4 -1" diffuse="0.7 0.7 0.7" castshadow="true"/>
    <geom name="floor" type="plane" size="1.2 1.2 0.01" material="floor"/>
    <camera name="cam" pos="0.95 -0.75 0.75" xyaxes="0.62 0.78 0 -0.38 0.3 0.87" fovy="50"/>
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.07 0.03" pos="0 0 0.03" material="joint"/>
      <body name="turret" pos="0 0 0.06">
        <joint name="yaw" type="hinge" axis="0 0 1" range="-2.2 2.2" damping="2"/>
        <geom type="cylinder" size="0.045 0.05" pos="0 0 0.05" material="arm"/>
        <body name="upper" pos="0 0 0.11">
          <joint name="shoulder" type="hinge" axis="0 -1 0" range="-0.4 1.6" damping="2"/>
          <geom type="sphere" size="0.045" material="joint"/>
          <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.03" material="arm"/>
          <body name="fore" pos="0.24 0 0">
            <joint name="elbow" type="hinge" axis="0 -1 0" range="-2.6 0.2" damping="2"/>
            <geom type="sphere" size="0.038" material="joint"/>
            <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.025" material="arm"/>
            <site name="tip" pos="0.235 0 0" size="0.02" rgba="1 0.75 0.1 1"/>
            <geom type="sphere" pos="0.235 0 0" size="0.022" rgba="1 0.75 0.1 1" contype="0" conaffinity="0"/>
          </body>
        </body>
      </body>
    </body>
    BALLS
  </worldbody>
  <actuator>
    <position joint="yaw" kp="60" ctrlrange="-2.2 2.2"/>
    <position joint="shoulder" kp="60" ctrlrange="-0.4 1.6"/>
    <position joint="elbow" kp="60" ctrlrange="-2.6 0.2"/>
  </actuator>
</mujoco>
"""


def _model() -> mujoco.MjModel:
    balls = "\n".join(
        f'<body name="{n}" mocap="true" pos="0.3 0 0.035"><geom type="sphere" size="0.035" '
        f'rgba="{r} {g} {b} 1" contype="0" conaffinity="0"/></body>'
        for n, (r, g, b) in COLORS.items()
    )
    m = mujoco.MjModel.from_xml_string(XML.replace("BALLS", balls))
    for i in range(m.ngeom):  # the arm passes through things: this is a reaching task
        m.geom_contype[i] = m.geom_conaffinity[i] = 0
    return m


class Reach3D:
    """Minimal env: reset(seed) -> obs, step(target joint angles) -> obs, distance, success."""

    def __init__(self, size: int = 224):
        self.m = _model()
        self.d = mujoco.MjData(self.m)
        self.size = size
        self.renderers: dict[int, mujoco.Renderer] = {}
        self.cam = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
        self.tip = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "tip")
        self.names = list(COLORS)

    def render(self, size: int | None = None) -> np.ndarray:
        s = size or self.size
        if s not in self.renderers:
            self.renderers[s] = mujoco.Renderer(self.m, s, s)
        r = self.renderers[s]
        r.update_scene(self.d, camera=self.cam)
        return r.render()

    def reset(self, seed: int, target: int | None = None) -> dict:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        pts: list[np.ndarray] = []
        while len(pts) < 3:  # three balls in front of the arm, apart from each other
            r, a = rng.uniform(0.22, 0.42), rng.uniform(-1.3, 1.3)
            p = np.array([r * np.cos(a), r * np.sin(a), 0.035])
            if all(np.linalg.norm(p - q) > 0.12 for q in pts):
                pts.append(p)
        for i, p in enumerate(pts):
            self.d.mocap_pos[i] = p
        self.target = int(rng.integers(0, 3)) if target is None else target
        q0 = np.array([rng.uniform(-0.5, 0.5), 0.9, -1.9])
        self.d.qpos[:3] = q0
        self.d.ctrl[:3] = q0
        self.q_cmd = q0.copy()
        mujoco.mj_forward(self.m, self.d)
        return self.obs()

    @property
    def instruction(self) -> str:
        return f"touch the {self.names[self.target]} ball"

    def obs(self) -> dict:
        return {"image": self.render(), "state": self.d.qpos[:3].astype(np.float32).copy()}

    def distance(self) -> float:
        return float(np.linalg.norm(self.d.site_xpos[self.tip] - self.d.mocap_pos[self.target]))

    def step(self, q_target: np.ndarray) -> dict:
        self.q_cmd = np.clip(np.asarray(q_target, np.float64), self.m.actuator_ctrlrange[:, 0],
                             self.m.actuator_ctrlrange[:, 1])
        self.d.ctrl[:3] = self.q_cmd
        mujoco.mj_step(self.m, self.d, SUBSTEPS)
        return self.obs()

    def ik(self, p: np.ndarray) -> np.ndarray:
        """Joint angles that put the fingertip at ``p`` (damped least squares on a scratch copy)."""
        d = mujoco.MjData(self.m)
        d.qpos[:3] = [np.arctan2(p[1], p[0]), 0.6, -1.2]
        jac = np.zeros((3, self.m.nv))
        for _ in range(200):
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            err = p - d.site_xpos[self.tip]
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacSite(self.m, d, jac, None, self.tip)
            J = jac[:, :3]
            d.qpos[:3] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)
            d.qpos[:3] = np.clip(d.qpos[:3], self.m.jnt_range[:3, 0], self.m.jnt_range[:3, 1])
        return d.qpos[:3].copy()


def expert_action(env: Reach3D, goal_q: np.ndarray) -> np.ndarray:
    return env.q_cmd + np.clip(goal_q - env.q_cmd, -MAX_DQ, MAX_DQ)


def expert_chunk(env: Reach3D, goal_q: np.ndarray, n: int = 8) -> np.ndarray:
    """The expert's next ``n`` commands from the current state (its controller is deterministic)."""
    k = np.arange(1, n + 1)[:, None] * MAX_DQ
    return (env.q_cmd + np.clip(goal_q - env.q_cmd, -k, k)).astype(np.float32)


def make_demos(root: str, episodes: int, seed: int = 0, dart: float = 0.04) -> None:
    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    env = Reach3D()
    rng = np.random.default_rng(seed + 10_000)
    for e in range(episodes):
        obs = env.reset(seed + e)
        goal = env.ik(env.d.mocap_pos[env.target] + np.array([0, 0, 0.03]))
        imgs, acts, states = [], [], []
        for _ in range(STEPS):
            a = expert_action(env, goal)
            imgs.append(obs["image"])
            states.append(obs["state"])
            acts.append(a.astype(np.float32))
            obs = env.step(a + rng.normal(0, dart, 3))  # DART: label clean, execute noisy
        np.savez_compressed(out / f"episode_{seed + e:05d}.npz", images=np.stack(imgs), actions=np.stack(acts),
                            state=np.stack(states), task=np.array(env.instruction))
        if e % 20 == 0:
            print(f"episode {e}: final distance {env.distance():.3f}", flush=True)


def dagger(run_dir: str, root: str, episodes: int, seed: int, execute: int = 8) -> None:
    """DAgger: the current policy drives, the expert labels every state the policy visits."""
    import torch

    from fmht.predict import PolicyRunner, Predictor

    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    env = Reach3D()
    runner = PolicyRunner(Predictor.load(run_dir), execute=execute)
    touched = 0
    for e in range(episodes):
        obs = env.reset(seed + e)
        torch.manual_seed(seed + e)
        runner.reset()
        goal = env.ik(env.d.mocap_pos[env.target] + np.array([0, 0, 0.03]))
        imgs, acts, states, chunks = [], [], [], []
        for _ in range(2 * STEPS):
            imgs.append(obs["image"])
            states.append(obs["state"])
            acts.append(expert_action(env, goal).astype(np.float32))
            chunks.append(expert_chunk(env, goal))
            obs = env.step(np.asarray(runner.act(obs["image"], state=obs["state"], task=env.instruction)))
            if env.distance() < TOUCH:
                touched += 1
                break
        np.savez_compressed(out / f"episode_{seed + e:05d}.npz", images=np.stack(imgs), actions=np.stack(acts),
                            action_chunks=np.stack(chunks), state=np.stack(states), task=np.array(env.instruction))
    print(f"{episodes} DAgger episodes -> {root} (policy touched the goal in {touched})")


def rollout(runner, env: Reach3D, seed: int, target: int | None = None, record: int = 0):
    import torch

    obs = env.reset(seed, target)
    torch.manual_seed(seed)
    runner.reset()
    frames, dists = [], []
    for _ in range(2 * STEPS):  # policies move more cautiously than the expert
        if record:
            frames.append(env.render(record))
            dists.append(env.distance())
        a = runner.act(obs["image"], state=obs["state"], task=env.instruction)
        obs = env.step(np.asarray(a))
        if env.distance() < TOUCH:
            break
    if record:
        frames.append(env.render(record))
        dists.append(env.distance())
    return env.distance(), frames, dists


POLICIES = {
    "ridge": dict(head="ridge", inputs=["cls", "mean", "state", "task_onehot"],
                  head_kwargs={"interact": True}),
    "ridge-patch": dict(head="ridge", inputs=["patch", "state", "task_onehot"], head_kwargs={"interact": True}),
    "mlp": dict(head="mlp", inputs=["cls", "mean", "state", "task_onehot"], epochs=150),
    "mlp-patch": dict(head="mlp", inputs=["patch", "cls", "state", "task_onehot"], epochs=150),
    # spatial-softmax keypoints need the full patch grid: extract without --patch-grid
    "mlp-kp": dict(head="mlp", inputs=["patch", "state", "task_onehot"], epochs=150, head_kwargs={"keypoints": 32}),
    "flow-kp": dict(head="flow", inputs=["patch", "state", "task_onehot"], epochs=200, lr=1e-3,
                    head_kwargs={"keypoints": 32}),
}


def evaluate(args: argparse.Namespace) -> None:
    import fmht
    from fmht.predict import PolicyRunner, Predictor

    env = Reach3D()
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for name in args.policies.split(","):
        run_dir = f"{args.runs}/{name}"
        fit_s = 0.0
        if not os.path.exists(f"{run_dir}/head.safetensors"):
            r = fmht.train(fmht.FeatureStore.open(args.store), progress=False, out_dir=run_dir, **POLICIES[name])
            fit_s = r.timings["fit_s"]
        runner = PolicyRunner(Predictor.load(run_dir), execute=args.execute)
        t0, finals = time.time(), []
        for s in range(args.episodes):
            finals.append(rollout(runner, env, 100_000 + s)[0])  # initial states not in the demos
        finals = np.array(finals)
        results[name] = {"success_rate": float(np.mean(finals < TOUCH)), "mean_final_distance": float(finals.mean()),
                         "fit_s": fit_s, "eval_s": time.time() - t0}
        print(f"{name}: success {100 * results[name]['success_rate']:.0f}%  final distance "
              f"{results[name]['mean_final_distance']:.3f}  (fit {fit_s:.1f}s)", flush=True)
        json.dump(results, open(args.out, "w"), indent=1)


def hero(args: argparse.Namespace) -> None:
    from PIL import Image, ImageDraw, ImageFont

    from fmht.predict import PolicyRunner, Predictor

    env = Reach3D()
    runner = PolicyRunner(Predictor.load(args.run_dir), execute=args.execute)
    tile, cols, rows = args.tile, 3, 2
    clips, tried = [], 0
    # one scene per row, all three instructions: the same image, the instruction picks the goal.
    # Scenes are *selected* (all three succeed); report the policy's success rate next to the GIF.
    for sd in range(200_000, 200_000 + args.max_scenes):
        row = []
        for tgt in range(3):
            dist, frames, dists = rollout(runner, env, sd, tgt, record=tile)
            row.append((env.instruction, frames, dists))
        tried += 1
        ok = [c[2][-1] < TOUCH for c in row]
        print(f"scene {sd}: {ok}", flush=True)
        if all(ok):
            clips += row
        if len(clips) == cols * rows:
            break
    print(f"{len(clips) // 3} of {tried} scenes kept")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    pad, head = 6, 64
    W, H = cols * tile + (cols + 1) * pad, head + rows * tile + (rows + 1) * pad
    n = max(len(c[1]) for c in clips) + 15
    out = []
    for i in range(n):
        canvas = Image.new("RGB", (W, H), (16, 18, 24))
        d = ImageDraw.Draw(canvas)
        d.text((pad + 4, 10), args.title, font=f_title, fill=(240, 240, 240))
        d.text((pad + 4, 36), args.subtitle, font=f_sub, fill=(160, 166, 180))
        for k, (instr, frames, dists) in enumerate(clips):
            r, c = divmod(k, cols)
            x, y = pad + c * (tile + pad), head + pad + r * (tile + pad)
            j = min(i, len(frames) - 1)
            canvas.paste(Image.fromarray(frames[j]), (x, y))
            done = dists[j] < TOUCH
            label = f'"{instr}"' + ("  ✓" if done else "")
            tw = d.textlength(label, font=font)
            d.rectangle((x + 4, y + 4, x + 12 + tw, y + 26), fill=(34, 139, 84) if done else (0, 0, 0))
            d.text((x + 8, y + 6), label, font=font, fill=(255, 255, 255))
        out.append(canvas.quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    out[0].save(args.out, save_all=True, append_images=out[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"wrote {args.out}: {len(out)} frames, {W}x{H}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("demos")
    a.add_argument("root")
    a.add_argument("--episodes", type=int, default=200)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--dart", type=float, default=0.04, help="std of the joint noise executed (not labelled)")
    g = sub.add_parser("dagger", help="roll out a policy, label its states with the expert")
    g.add_argument("run_dir")
    g.add_argument("root")
    g.add_argument("--episodes", type=int, default=150)
    g.add_argument("--seed", type=int, default=50_000)
    g.add_argument("--execute", type=int, default=8)
    b = sub.add_parser("eval")
    b.add_argument("store")
    b.add_argument("--policies", default="ridge,mlp")
    b.add_argument("--episodes", type=int, default=50)
    b.add_argument("--execute", type=int, default=4)
    b.add_argument("--runs", default="runs/reach3d")
    b.add_argument("--out", default="reach3d_closed_loop.json")
    c = sub.add_parser("hero")
    c.add_argument("run_dir")
    c.add_argument("--execute", type=int, default=4)
    c.add_argument("--tile", type=int, default=256)
    c.add_argument("--fps", type=int, default=12)
    c.add_argument("--max-scenes", type=int, default=40)
    c.add_argument("--title", default="Frozen DINOv2-S + language-conditioned policy head, trained on CPU")
    c.add_argument("--subtitle", default="MuJoCo, closed loop, unseen scenes: same image, the instruction decides")
    c.add_argument("--out", default="hero.gif")
    args = ap.parse_args()
    {"demos": lambda: make_demos(args.root, args.episodes, args.seed, args.dart), "eval": lambda: evaluate(args),
     "dagger": lambda: dagger(args.run_dir, args.root, args.episodes, args.seed, args.execute),
     "hero": lambda: hero(args)}[args.cmd]()


if __name__ == "__main__":
    main()
