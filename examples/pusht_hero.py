"""Render the README hero GIF: closed-loop PushT rollouts of a policy trained on frozen features.

Rolls the policy out from many initial states, keeps the best episodes and tiles them into a
looping GIF. The episodes are *selected*: report the policy's average numbers next to the GIF.

    python examples/pusht_hero.py runs/pusht/flow-kp-lora --sample --seeds 0-79 --out docs/assets/hero.gif
"""

from __future__ import annotations

import argparse

import gym_pusht  # noqa: F401  (registers the environment)
import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from fmht.predict import PolicyRunner, Predictor

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def rollout(runner: PolicyRunner, seed: int, tile: int, every: int, max_steps: int = 300):
    """Frames and the coverage shown in each, cut at the moment of maximum coverage."""
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed)
    runner.reset()
    frames, covs, cur = [], [], 0.0

    def grab() -> None:
        frames.append(np.asarray(Image.fromarray(env.render()).resize((tile, tile), Image.LANCZOS)))
        covs.append(cur)

    for t in range(max_steps):
        if t % every == 0:
            grab()
        action = runner.act(obs["pixels"], state=obs["agent_pos"])
        obs, _, terminated, truncated, info = env.step(np.asarray(action, np.float32))
        cur = float(info["coverage"])
        if cur > 0.95:
            break
        if terminated or truncated:
            break
    grab()
    env.close()
    k = int(np.argmax(covs))  # the episode's score is its maximum coverage: end the clip there
    return frames[: k + 1], covs[: k + 1], covs[k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--seeds", default="0-79", help="initial states to try, e.g. 0-79")
    ap.add_argument("--tiles", default="3x2", help="columns x rows")
    ap.add_argument("--tile", type=int, default=224)
    ap.add_argument("--every", type=int, default=2, help="record every n-th control step")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--execute", type=int, default=16)
    ap.add_argument("--sample", action="store_true", help="flow head: sampled chunks")
    ap.add_argument("--title", default="Frozen DINOv2-S + LoRA stage 2 + flow policy, CPU-trained")
    ap.add_argument("--subtitle", default="PushT, closed loop, selected episodes")
    ap.add_argument("--out", default="hero.gif")
    args = ap.parse_args()

    lo, hi = (int(v) for v in args.seeds.split("-"))
    cols, rows = (int(v) for v in args.tiles.split("x"))
    p = Predictor.load(args.run_dir)
    if args.sample:
        p.head.noise_scale = 1.0
    runner = PolicyRunner(p, execute=args.execute)

    eps = []
    for seed in range(lo, hi + 1):
        frames, covs, best = rollout(runner, seed, args.tile, args.every)
        print(f"seed {seed:3d}: max coverage {best:.3f} ({len(frames)} frames)", flush=True)
        eps.append((best, seed, frames, covs))
    eps.sort(key=lambda e: -e[0])
    chosen = sorted(eps[: cols * rows], key=lambda e: e[1])
    print("chosen seeds:", [(s, round(b, 3)) for b, s, _, _ in chosen])

    tile, head, pad = args.tile, 64, 6
    W, H = cols * tile + (cols + 1) * pad, head + rows * tile + (rows + 1) * pad
    n = max(len(e[2]) for e in chosen) + args.fps  # hold the final state for a second
    f_title, f_sub, f_tag = _font(FONT_BOLD, 18), _font(FONT, 14), _font(FONT_BOLD, 15)
    out = []
    for i in range(n):
        canvas = Image.new("RGB", (W, H), (16, 18, 24))
        d = ImageDraw.Draw(canvas)
        d.text((pad + 4, 10), args.title, font=f_title, fill=(240, 240, 240))
        d.text((pad + 4, 36), args.subtitle, font=f_sub, fill=(160, 166, 180))
        for k, (_, _, frames, covs) in enumerate(chosen):
            r, c = divmod(k, cols)
            x, y = pad + c * (tile + pad), head + pad + r * (tile + pad)
            j = min(i, len(frames) - 1)
            canvas.paste(Image.fromarray(frames[j]), (x, y))
            cov = covs[j]
            done = cov > 0.95
            label = "success" if done else f"coverage {int(100 * cov):2d}%"
            bg = (34, 139, 84) if done else (0, 0, 0)
            tw = d.textlength(label, font=f_tag)
            d.rectangle((x + 4, y + 4, x + 12 + tw, y + 26), fill=bg)
            d.text((x + 8, y + 6), label, font=f_tag, fill=(255, 255, 255))
        out.append(canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    out[0].save(args.out, save_all=True, append_images=out[1:], duration=int(1000 / args.fps), loop=0,
                optimize=True)
    print(f"wrote {args.out}: {len(out)} frames, {W}x{H}")


if __name__ == "__main__":
    main()
