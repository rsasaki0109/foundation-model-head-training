# foundation-model-head-training (`fmht`)

**Freeze a foundation model, cache its features once, and train task heads in seconds on a CPU.**

[![Live demo](https://img.shields.io/badge/live%20demo-teach%20your%20phone%20camera-2f6fed)](https://rsasaki0109.github.io/foundation-model-head-training/cam.html)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rsasaki0109/foundation-model-head-training/blob/claude/fervent-knuth-yygoyp/notebooks/quickstart.ipynb)

<p align="center">
  <img src="docs/assets/hero.gif" width="792" alt="A MuJoCo arm touching the ball named in each instruction, driven by a policy head on frozen DINOv2-S features">
</p>
<p align="center"><sub>Closed loop in MuJoCo. A small MLP head on frozen DINOv2-S features, trained on CPU, reads the
camera image, its joint angles and the instruction. Each row is one unseen scene: the image is the same,
and the instruction picks the goal. These are 2 of 10 scenes, kept because all three instructions
succeed. Over 50 unseen scenes the policy succeeds in 58% (64% of 150 with LoRA stage 2) (<a href="#3-d-simulation-mujoco">numbers</a>,
<a href="examples/mujoco_reach3d.py">script</a>).</sub></p>

[日本語の README はこちら](README.ja.md) · [Design notes and related work](docs/design.md) · [Project page](https://rsasaki0109.github.io/foundation-model-head-training/)

> **Point your phone camera:** open the [live camera demo](https://rsasaki0109.github.io/foundation-model-head-training/cam.html) on your phone. The camera starts and it names what it sees from 1,000 categories, live, with no setup (frozen DINOv2-S + its ImageNet linear head, in the browser). For your own classes (inspection OK / NG with an alarm, sorting, presence), switch to “Teach my own”: automatic counting with CSV export, “unknown” rejection, on-device saving, and offline use from the home screen.
>
> **Play instantly:** the [project page](https://rsasaki0109.github.io/foundation-model-head-training/#play) trains heads on 500 cached CIFAR-10 features in milliseconds and replays the 3-D robot policy, with nothing to download but 2 MB.
> To use your own images, the [browser demo](https://rsasaki0109.github.io/foundation-model-head-training/demo.html) runs frozen
> DINOv2-S in your browser (ONNX Runtime Web). It caches features and trains ridge, NCM and
> logistic-regression heads in milliseconds. The trained head downloads as an fmht run
> directory that `fmht.Predictor.load()` opens directly.

```
 images ──► frozen DINOv2/v3 · JEPA · SigLIP 2 · CLIP · RADIO ──► feature store (once) ──► heads (seconds, many times)
                                                                  fp16/int8 · memmap         ridge · logreg · linear · mlp
                                                                  resumable · shareable      attentive · EP · dense · policy
```

Most downstream uses of a foundation model (classifiers, regressors, segmenters, robot
policies) only need a small head on top of frozen features. The backbone forward pass is
the expensive part, and it does not depend on the head. Yet typical training code repeats
it for every epoch and every hyper-parameter trial, which is why most of this work assumes
a GPU.

`fmht` runs the backbone **exactly once**, stores the features in a compact,
content-addressed, resumable **feature store**, and does everything else on that cache.
On a cheap CPU box, featurising runs for hours to days. After that, every new head, task or
hyper-parameter sweep takes seconds to minutes. Feature stores can be shared on the Hugging
Face Hub, so other people can skip the expensive step entirely.

## Highlights

- **Many foundation models, one API.** DINOv2 / DINOv2-registers / **DINOv3**, **I-JEPA**,
  **V-JEPA 2**, **SigLIP 2** / SigLIP / CLIP, C-RADIO, any `timm` or `open_clip` model, or
  your own (`py:my_pkg:build`). CLS and register tokens are detected automatically.
- **Extraction is separate from training.** A content-addressed cache means the same command
  is an instant cache hit, a changed config can never reuse stale features, and an
  interrupted multi-day run **resumes** where it stopped.
- **Compact, out-of-core storage.** fp16 / bf16 / **int8** (per-vector scale), `.npy`
  memmaps for datasets larger than RAM, patch tokens pooled to a configurable grid,
  multi-layer features, and **augmented views cached** at extraction time.
- **CPU-first training engine.**
  - closed-form **ridge** (every λ from one eigendecomposition)
  - full-batch **L-BFGS logreg**, plus **NCM** and **k-NN** baselines
  - **parallel hyper-parameter sweeps**: each batch is gathered once and feeds every config
  - storage-dtype RAM residency, no DataLoader overhead
  - free feature-space augmentation (noise, dropout, mixup, token drop, grid flip;
    LOFF-TA-style)
- **Many heads and tasks.**
  - heads: linear, MLP, **attentive probe**, **efficient probe (EP)**, dense/segmentation,
    multi-layer fusion
  - tasks: classification, multi-label, regression, segmentation, **robot policy**
  - **multi-backbone fusion** (e.g. DINOv2 + SigLIP 2) and **zero-shot text init** for VLMs
- **Robotics and Physical AI.**
  - **LeRobot datasets** (v3.0 / v2.x) straight from the Hub, plus a simple `.npz` episode
    format
  - **action chunking**, frame **history**, and episode-grouped validation
  - `PolicyRunner` for closed-loop control
  - `fmht latency` to check that a backbone fits your control rate
- **Benchmarks.** One command produces accuracy × fit time × throughput × store size ×
  peak RAM × **$ cost**. `fmht estimate` predicts how long your CPU needs for N images.
- **GPU when available.** CUDA / MPS are used automatically for extraction, with
  fp16 / bf16 autocast.
- **Python API and CLI**, YAML recipes, ONNX export of heads.

## Install

```bash
# until the first PyPI release, install from GitHub:
pip install "foundation-model-head-training[hf] @ git+https://github.com/rsasaki0109/foundation-model-head-training"
# once released on PyPI:
pip install "foundation-model-head-training[hf]"          # + Hugging Face backbones
pip install "foundation-model-head-training[all]"         # + timm, open_clip, datasets, onnx
# CPU-only torch wheels are much smaller:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 60-second tour (CLI)

```bash
fmht doctor                                   # hardware + CPU tuning tips
fmht models                                   # curated backbone zoo
fmht estimate dinov2-s --images 100000        # how long will extraction take here?

# 1) extract once (resumable, cached)   data/pets/{train,val}/<class>/*.jpg
fmht extract dinov2-s folder:data/pets --split train,val --out feats/pets

# 2) train heads in seconds
fmht train --train feats/pets/train --val feats/pets/val --head logreg --out runs/pets
fmht train --train feats/pets/train --val feats/pets/val --head linear \
           --sweep "lr=1e-3,3e-3,1e-2 weight_decay=0,1e-4"          # 6 configs, one pass

# 3) use it
fmht predict runs/pets cat.jpg dog.jpg
fmht latency runs/pets
fmht export  runs/pets head.onnx
```

Data specs: `folder:` (ImageNet layout), `csv:` / `jsonl:` (path, label or numeric
targets, multi-label `a;b`), `tv:CIFAR10` (torchvision), `hf:beans` (HF datasets),
`seg:` (images/ + masks/), `episodes:` (robot demos, .npz), `lerobot:` (LeRobot Hub
datasets, v3.0 / v2.x), `synthetic:shapes` (offline demo).

## Python API

```python
import fmht

train = fmht.extract("dinov2-s", "tv:CIFAR10", split="train")
test  = fmht.extract("dinov2-s", "tv:CIFAR10", split="test")

res = fmht.train(train, head="logreg", test_stores=test, out_dir="runs/c10")
print(res.metrics)          # {'val_acc': ..., 'test_acc': ..., ...}
print(res.timings)          # fit seconds, peak RSS, head params, ...

pred = fmht.Predictor.load("runs/c10")
pred.predict(["img.jpg"])["label"]
```

More examples:

- [`examples/quickstart.py`](examples/quickstart.py): offline, about 30 s
- [`examples/robot_reach_policy.py`](examples/robot_reach_policy.py)
- [`examples/zero_shot_init.py`](examples/zero_shot_init.py)
- YAML recipes in [`recipes/`](recipes) (`fmht run recipes/cifar10_dinov2.yaml`)

## Visual inspection from good photos only

**[Try it with your camera](https://rsasaki0109.github.io/foundation-model-head-training/live.html)**: point it at your desk, it learns by itself, and whatever goes missing, turns up or moves glows red (runs on your device). Wrong result? Press “This is good” or “This is defective” and it learns on the spot. **[Watch the 30-second video](https://rsasaki0109.github.io/foundation-model-head-training/inspect.html)**

<p align="center"><img src="docs/assets/desk.jpg" width="820" alt="A desk judged OK; the spot of a missing phone, a moved cup and a new sticky note glow red"></p>
<p align="center"><sub>Real verdicts of the live page on edited photos of a desk (photo: Sajjad Hussain M, Burst).</sub></p>

The same idea for products, on a PC:

Defect photos are hard to collect, so `fmht inspect` needs none. It stores the frozen patch
features of good parts and flags whatever is far from all of them. No training, no GPU.

```bash
fmht inspect fit  photos/good -o runs/part-a          # ~50 photos of good parts
fmht inspect test runs/part-a holdout/good holdout/bad # misses and false alarms on your own parts
fmht inspect run  runs/part-a camera/ -o results --watch  # judge new photos as they arrive
```

`run` writes `results.csv`, `report.html` and a picture of every NG part with the suspicious
area marked. A restart continues where it stopped, and an unreadable photo is reported as
ERROR, never as OK. The part is located automatically and the background is ignored: check `area.jpg` after `fit`.

VisA, 50 good photos per product, DINOv2-S at 448 px, about 0.4 s per photo on a 4-core CPU:

| Product | Missed defects | False alarms | AUROC |
|---|--:|--:|--:|
| pipe_fryum | 1% | 16% | 0.987 |
| pcb4 | 2% | 17% | 0.983 |
| chewinggum | 3% | 12% | 0.984 |
| fryum | 8% | 6% | 0.963 |
| candle | 9% | 8% | 0.957 |
| pcb1 | 9% | 13% | 0.970 |
| pcb3 | 9% | 23% | 0.948 |
| cashew | 14% | 4% | 0.955 |
| capsules | 15% | 8% | 0.963 |
| pcb2 | 17% | 19% | 0.897 |
| macaroni1 | 28% | 7% | 0.902 |
| macaroni2 | 43% | 16% | 0.794 |
| **mean** | **13%** | **12%** | **0.942** |

**Use it to assist a human inspector, not to replace one.** At these settings about one defect in eight is
missed, and small flaws in photos of many parts (macaroni) are missed far more often. One part per photo, fixed
lighting and a fixed camera should help; this has not been tested on a real production line. `--sigma 0.5` or `0` misses fewer
defects and rejects more good parts. The defaults (sigma, top 0.5% of patches, background removal) were chosen on
these same test images, so expect somewhat worse results on new products: always run `fmht inspect test` first.
Splitting photos into 2×2 tiles was tried and did not help overall.
Reproduce with [`scripts/bench_visa.py`](scripts/bench_visa.py) ([raw numbers](docs/benchmarks/visa_good_only.json)).

### Missed a defect? Copy its photo

Copy the photo of the missed defect to `results/confirmed_bad/`, or move an NG picture there. Nobody has to mark where
the defect is. A running `--watch` (or the next `run`) learns it. Defect photos you already have go in at the start:

```bash
fmht inspect fit photos/good --bad photos/bad -o runs/part-a
```

| Missed / false alarms | Good photos only | + 1 defect photo | + 3 | + 10 |
|---|--:|--:|--:|--:|
| VisA, mean of 12 products | 13% / 13% | 12% / 13% | 9% / 12% | **8% / 12%** |
| of these: macaroni1 | 31% / 8% | 21% / 10% | 14% / 10% | **13% / 10%** |
| of these: macaroni2 | 42% / 12% | 41% / 13% | 32% / 10% | **28% / 9%** |
| Wires | 7% / 17% | 7% / 17% | 5% / 15% | **3% / 12%** |
| Coins | 18% / 27% | 15% / 26% | 13% / 26% | **8% / 24%** |
| Sheet metal | 0% / 20% | 0% / 14% | 0% / 10% | **0% / 8%** |

A small linear head is trained on the frozen features, defect patches against the oddest good patches, in well under a second on CPU. Its
response adds to the distance from good, so unknown defects are still looked for. Teaching one kind of wire
defect left the other kind about where it was (10% to 8% missed, 3% to 4%).
Randomly chosen defect photos, 4 draws, judged on photos that were not taught. The settings were chosen on VisA; wires, coins and
sheet metal were only used to check. Like a wrong "good", a good part taught as a defect can only be undone by running `fit` again.
[Raw numbers](docs/benchmarks/known_defects.json).

### Fewer misses with a larger model? Sometimes

```bash
fmht inspect fit photos/good -o runs/part-a-precise --backbone dinov2-b --image-size 672
```

| Missed / false alarms | Default (S, 448 px) | S, 672 px | B, 672 px |
|---|--:|--:|--:|
| VisA, mean of 12 products | 14% / 13% | 11% / 12% | **9% / 11%** |
| Stripped wires | **5% / 20%** | 5% / 18% | 20% / 15% |
| Coins | 22% / 28% | 18% / 35% | 32% / 18% |
| Sheet metal | 0% / 20% | 0% / 20% | 0% / 20% |
| Time per photo, 4-core CPU | 0.4 s | not measured | 2.8 s |

The large setting was found on VisA and helps there, above all on small parts (macaroni2: 35% to 15% missed). On
wires and coins, which played no part in that choice, it misses **more**. So the default stays, and the large setting is
worth a try on small parts: fit both and compare them with `fmht inspect test` on your own photos.
Each cell judges only 40 good and 40 defective photos per product, so differences of up to about 10 points on a single product can be chance.
Adding features from middle layers and other ways of scoring did not help.
([raw numbers](docs/benchmarks/inspect_precise.json))

### Does it need a foundation model?

Not for every part, but it is the safest default. Same method, only the feature extractor changes
(AUROC × 100; 100 = perfect, 50 = chance):

| Features | Mean | Circuit board | Cashew | Candle | Macaroni | Wire |
|---|--:|--:|--:|--:|--:|--:|
| DINOv2-S (foundation model, the default) | **93** | 95 | 95 | 91 | 88 | 94 |
| DeiT-S (same size, supervised on ImageNet) | **85** | 92 | 96 | 89 | 66 | 80 |
| WideResNet-50 (ImageNet) | **84** | 83 | 94 | 77 | 90 | 78 |
| ResNet-18 (ImageNet) | **79** | 90 | 88 | 79 | 69 | 71 |
| Raw pixels, no network | **75** | 85 | 95 | 70 | 62 | 62 |
| DINOv2-S architecture, untrained | **74** | 83 | 93 | 71 | 63 | 61 |

On an easy product (cashew: fixed background, obvious defects) raw pixels do as well. The gap opens on hard
ones such as stripped wires, and DINOv2-S is the only one that stays at 88 or above on all five. What matters is the
pretraining: the same architecture with random weights is no better than raw pixels.

This is a small comparison (25 good photos learned, 40 good and 40 defective judged per product), so gaps of a few points are
noise. The method was tuned with DINOv2, and the ResNets see 256 px images (their usual setting) against
448-512 px, so both facts favour DINOv2. A small model trained on many defect photos of one fixed part was not
tested. Reproduce with [`scripts/bench_inspect_models.py`](scripts/bench_inspect_models.py)
([raw numbers](docs/benchmarks/inspect_models.json)).

### False alarm? Move the picture

When a good part is marked NG, move its picture from `results/ng/` to `results/confirmed_good/`. A running
`--watch` (or the next `run`) learns the original photo, and similar parts pass from then on.

| | Missed, before | False alarms, before | Missed, with feedback | False alarms, with feedback |
|---|--:|--:|--:|--:|
| Wires | 7% | 23% | 7% | 16% |
| Coins | 21% | 26% | 20% | 18% |
| Sheet metal, camera 1 | 0% | 43% | 0% | 15% |
| Sheet metal, camera 2 | 0% | 40% | 0% | 7% |
| VisA, mean of 12 | 13% | 13% | 13% | 13% |

Simulated: photos arrive one by one, are judged first, and every false alarm is then confirmed.
It helps when the appearance drifts, and does little when it does not (VisA). Confirmed photos never raise the threshold: that variant
missed clearly more defects (coins 21% → 36%). Two cautions: a defect confirmed by mistake is learned as good, and
the only undo is to run `fit` again; after 200 confirmed photos, fit again on recent ones.
[Raw numbers](docs/benchmarks/confirmed_good.json).

### Three datasets it was not tuned on

Same defaults, CC BY 4.0 data of real parts:

| Dataset | Good photos | Missed defects | False alarms | AUROC |
|---|--:|--:|--:|--:|
| [Stripped wires](https://zenodo.org/records/16686806), several colours mixed | 50 | 7% | 23% | 0.942 |
| | 200 | 13% | 16% | 0.927 |
| [Coins](https://zenodo.org/records/18773634) from a production line, both faces mixed | 50 | 21% | 26% | 0.865 |
| | 200 | 22% | 12% | 0.915 |
| [Sheet metal cracks](https://zenodo.org/records/18731788), 2 cameras, one model each | first 50 | 0% | 41% | 0.998+ |
| | 50 spread over the session | <1% | 12% | 0.994+ |

- **Take good photos across the whole shift.** With the first 50 sheet-metal photos, false alarms rose from
  6 of 41 in the first third of the later photos to 21 of 40 in the last third. The appearance drifted. The spread-out
  row was run after seeing this.
- Sheet metal and coins have good and defective parts photographed at different times, so part of those scores may
  come from the session, not the defect. Treat them as optimistic. Wires are the cleanest of the three.

[Raw numbers](docs/benchmarks/public_good_only.json).

## Robotics: behaviour cloning on frozen features

```bash
fmht demo-data reach data/reach               # toy visuomotor episodes (.npz: images, actions, state)
fmht extract dinov2-s episodes:data/reach --chunk 8 --pool cls,mean,patch --patch-grid 4 --out feats/reach
fmht train --train feats/reach/train --head mlp --history 2 --epochs 60 --out runs/reach
fmht latency runs/reach                        # DINOv2-S: ~40 ms / ~25 Hz on 4 vCPUs
```

```python
from fmht.predict import Predictor, PolicyRunner
runner = PolicyRunner(Predictor.load("runs/reach"), execute=4)   # receding horizon
runner.reset()
action = runner.act(camera_image, state=joint_state)
```

### LeRobot datasets

Any [LeRobot](https://github.com/huggingface/lerobot) dataset on the Hub (codebase
**v3.0** and **v2.x**, video or image features) can be used directly. The adapter reads
parquet and mp4 with `pyarrow` + `PyAV`, so the `lerobot` package is not required.

```bash
pip install "foundation-model-head-training[hf,lerobot]"
fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --out feats/pusht
fmht extract dinov2-s lerobot:lerobot/aloha_sim_insertion_human --camera observation.images.top \
     --episodes 0-39 --out feats/aloha
fmht train --train feats/pusht/train --head mlp --history 2 --out runs/pusht
```

- Each frame's target is its action chunk (`--chunk`).
- `observation.state` becomes the `state` input.
- Validation holds out whole episodes.
- `extra_keys=["next.reward", "next.success"]` keeps reward/success columns for reward models.
- Multi-camera datasets: extract once per `--camera` and train on the fused stores
  (`--train cam_a,cam_b`).
- See [`examples/lerobot_policy.py`](examples/lerobot_policy.py).

Real data: `lerobot/pusht`, episodes 0-119 (14.3k frames), frozen DINOv2-S, 4 vCPUs.
Extraction took 8.3 min (28.9 frames/s; video decoding is not the bottleneck). Validation
uses 12 held-out episodes, and actions are in pixels:

| policy | next-action MAE | 16-step chunk MAE | fit |
|---|---|---|---|
| repeat current state (no learning) | 14.3 | 46.7 | - |
| `ridge` on state only | 13.7 | 41.1 | <1 s |
| DINOv2-S + `logreg` | **12.6** | 34.5 | 26 s |
| DINOv2-S + `mlp` | 14.7 | **31.2** | 9 s |

The visual features mainly help to predict *where the agent will go next* (chunk error
-24% compared with state only).

<p align="center"><img src="docs/assets/pusht.gif" width="560" alt="PushT closed-loop rollouts"><br>
<sub>6 best of 80 PushT initial states; averages are in the tables below.</sub></p>

**Closed loop in the PushT simulator.** This was measured with
[`examples/pusht_closed_loop.py`](examples/pusht_closed_loop.py) under the Diffusion Policy
protocol (gym-pusht). Heads were trained on all 206 demos with frozen DINOv2-S. Every policy
starts from the same 50 initial states and runs at most 300 steps. Each step predicts a
16-step chunk and executes the first *n* actions. The table shows average max coverage of
the goal; raw numbers are in
[`docs/benchmarks/pusht_closed_loop.json`](docs/benchmarks/pusht_closed_loop.json).

| policy | execute 8 | execute 16 |
|---|---|---|
| stay still (no learning) | 0.081 | - |
| `ridge` on state only | 0.096 | - |
| DINOv2-S + `ridge` | 0.134 | 0.154 |
| DINOv2-S + `mlp` | 0.137 | 0.151 |
| DINOv2-S + `mlp`, 2-frame history | 0.114 | - |
| DINOv2-S patch tokens + `ep` | 0.130 | - |
| DINOv2-S + `flow` (noise-free path) | 0.142 | 0.302 |
| DINOv2-S + `flow`, sampled | 0.267 | 0.335 |
| 16×16 patch tokens (PCA 64) + 32 spatial-softmax keypoints + `mlp` | - | 0.212 |
| 16×16 patch tokens (PCA 64) + 32 spatial-softmax keypoints + `flow`, sampled | - | 0.394 |
| 16×16 patch tokens (PCA 64) + 32 spatial-softmax keypoints + `flow` | - | **0.424** (2 / 50 succeed) |
| same + LoRA stage 2 on blocks 8-11 (`fmht finetune`, 2 epochs) | - | 0.418 (1 / 50) |
| same + LoRA stage 2 on blocks 8-11, 6 epochs, sampled (range over epochs 2-6) | - | 0.43-0.53 |
| same + LoRA stage 2 on blocks **4-11**, 8 epochs, sampled (range over epochs 3-7) | - | 0.55-0.61 (up to 5 / 50) |

The best checkpoints were picked on these 50 initial states, so the table is optimistic. On
150 initial states (seeds 0-149):

| policy (execute 16) | avg max coverage | success |
|---|---|---|
| keypoints + `flow`, frozen | 0.385 | 5 / 150 |
| keypoints + `flow`, frozen, sampled | 0.431 | 3 / 150 |
| keypoints + `flow` + LoRA on blocks 4-11 (epoch 5 of 8), sampled | **0.527** | **10 / 150** |

What this shows:

- **Where things are matters most.** Spatial-softmax keypoints over the full patch grid
  (`head_kwargs={"keypoints": 32}` with a `patch` input) gave the best result. Coverage rose
  from 0.30 to 0.42 for the flow head, and 2 of 50 episodes succeeded. A global embedding
  blurs exactly the pose information that pushing needs.
- **Real success is still rare.** Success (coverage > 95%) was 0-2 / 50 for every policy. End-to-end
  image policies reach about 0.7-0.9 average coverage on this task (Diffusion Policy, IBC,
  LSTM-GMM), and the Diffusion Policy paper reports that *frozen* pretrained encoders fall
  well short of fine-tuned ones here. A frozen global embedding of a 96×96 render does not
  pin down the T's pose precisely enough for contact-rich pushing.
- **The demonstrations are multimodal.** Regression heads average the ways around the T, so
  they hesitate in front of it. The flow head's sampled chunks commit to one way and reach
  2.0-2.2× the coverage of regression heads with the same features.
- **Commitment matters.** Executing more of each sampled chunk helps: flow coverage was
  0.158, 0.267 and 0.335 for 4, 8 and 16 executed steps.
- **LoRA stage 2 helps once it adapts enough of the backbone.** Two epochs on blocks 8-11
  changed nothing. Adapting blocks 4-11, from cached layer-3 tokens, lifted sampled coverage
  from 0.43 to 0.53 and tripled the successes on 150 initial states (3 to 10 / 150). The run
  took 8 epochs, 3.4 h on 4 vCPUs; the gain was there by epoch 3, about 75 min. That is a
  real gain, but it is still far from end-to-end policies (0.7-0.9).
- **Pick checkpoints in closed loop, and confirm on fresh seeds.** The validation flow loss
  was lowest at epoch 3 and then rose, but chunk MAE kept falling and control peaked at
  epochs 4-6. `finetune(..., save_epochs=True)` / `--save-epochs` writes every epoch as a run
  directory for that reason. Picking the best of many checkpoints on 50 episodes overstates
  the result: 0.61 there became 0.53 on 150 episodes.
- **Offline error does not predict control.** Chunk MAE ranks `mlp` ≈ `flow` ≫ `ridge`; in
  closed loop the order is `flow` ≫ `mlp` ≈ `ridge`.

For tasks like PushT, use cached frozen features for fast iteration and as a baseline.
Expect to need longer fine-tuning or end-to-end training for real success.

Measured with [`examples/robot_reach_policy.py`](examples/robot_reach_policy.py)
(100 toy demos, frozen DINOv2-S, 4 vCPUs). A `ridge` policy fits in **0.1 s**. In closed
loop it brings the agent from an average distance of 0.35 to **0.021** from a goal that is
only visible in pixels. One lesson is built into the demo generator (`--dart-noise`):
without noise-injected demonstrations, the same policy reached only about half the goals
because of compounding errors. Frozen features do not remove the need for recovery data.

Episodes are `*.npz` files with `images (T,H,W,3)`, `actions (T,A)` and optional
`state (T,S)`. Each frame's target is the next `chunk` actions. Validation holds out whole
episodes.

### Stage 2: LoRA on the top blocks

When frozen features plateau, fine-tune only the top of the backbone without leaving the
cached-feature workflow. Cache the tokens of an intermediate layer once. Then train LoRA
adapters on the blocks above it together with your best head. The bottom blocks are never
recomputed, so a step costs about one forward pass of the whole model, and that is
feasible on a CPU.

```bash
fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --pool tokens --layers 7 --out feats/tok7
fmht finetune runs/pusht/flow-kp feats/tok7 --out runs/pusht/flow-kp-lora --epochs 3 --save-epochs
fmht predict runs/pusht/flow-kp-lora frame.png    # adapters are merged into the backbone
```

The new run directory is an ordinary run. The adapters are merged at load time, so
`Predictor`, `PolicyRunner` and `fmht export --full` work unchanged with no extra latency.
The epoch with the best validation score is kept, including epoch 0, the head you started
from. With `--save-epochs` every epoch is also written to `<out>/epoch<N>`, so you can pick
by closed-loop success. Caching a lower layer (`--layers 3` adapts 8 of 12 blocks) costs the
same disk space and about the same time per sample on PushT, and worked better there. Supported backbones
are HF ViT/DINOv2-style encoders and toy-vit. Heads trained with frame history or on fused
backbones are not supported yet.

### Language-conditioned policies

Episodes may carry an instruction (`task` string in the `.npz`, or LeRobot's `task_index`).
With several instructions in the data, policy heads get a `task_onehot` input automatically:

- Linear heads (`ridge`, `logreg`, `linear`) cross the features with the instruction: one
  shared readout plus one readout per instruction.
- `mlp` applies FiLM, so the instruction scales and shifts every hidden layer.

Plain concatenation cannot express "go to the *red* goal". That target is linear in the goal
positions, but which goal applies depends on the instruction.

```bash
fmht demo-data reach data/reach_lang --goals 2      # red + green goal, "reach the red dot"
fmht extract dinov2-s episodes:data/reach_lang --chunk 8 --out feats/reach_lang
fmht train --train feats/reach_lang/train --head ridge --out runs/reach_lang
```

```python
runner.act(camera_image, state=joint_state, task="reach the red dot")
```

Measured with [`examples/language_reach_policy.py`](examples/language_reach_policy.py)
(160 demos, two goals always visible, frozen DINOv2-S, `ridge`). Closed loop over 12
trials:

| policy | final distance | reached instructed goal | reached the other goal | fit |
|---|---|---|---|---|
| without instruction | 0.278 | 3 / 12 | 3 / 12 | 0.1 s |
| with instruction | **0.086** | **7 / 12** | 0 / 12 | 0.7 s |

### 3-D simulation (MuJoCo)

[`examples/mujoco_reach3d.py`](examples/mujoco_reach3d.py) is a small 3-D task with language
conditioning. A 3-joint arm faces a red, a green and a blue ball at random places, and the
instruction names one of them. A scripted expert (IK and a speed-limited joint controller, with
DART noise) records the demonstrations. The policy sees the 224-px camera image, its joint
angles and the instruction. Results over 50 unseen scenes, with frozen DINOv2-S on 4 vCPUs:

| demos | head | success | mean final distance |
|---|---|---|---|
| 200 | `ridge` (instruction-crossed) | 52% | 0.144 m |
| 200 | `mlp` / `flow` on 32 spatial-softmax keypoints | 16% / 28% | 0.35 / 0.29 m |
| 800 | `ridge` (fit 5 s) | 50% | 0.141 m |
| 800 | `mlp` on cls + mean (fit 106 s) | 58% | 0.132 m |
| 800 | same + LoRA stage 2 on blocks 4-11 (3 epochs, 2.1 h; every epoch) | **62%** | 0.111 m |

On 150 unseen scenes, stage 2 took the `mlp` policy from 58% to **64%** success, and the
final distance from 0.143 m to 0.120 m. Every epoch gave the same direction, but with 150
scenes the gap is only about one standard error: a small, consistent gain, not a step change.
Offline validation error barely moved (action MAE 0.042 to 0.041). The layer-3 token cache is
7.5 GB for 40k frames, so it was read memory-mapped (`--memmap`).

**DAgger works better here, and it is cheap on frozen features.** In each round the current
policy drives 200 new scenes. The expert labels every state the policy visits with its own
8-step chunk (`action_chunks` in the episode files). Only the new frames are featurised,
about 8 minutes per round, then merged into the store (`fmht store merge`) and the head is
retrained in about 3 minutes. On the same 150 unseen scenes:

| DAgger round | 0 (800 demos) | 1 | 2 | 3 |
|---|---|---|---|---|
| success | 58% | 53% | 63% | **66%** |
| mean final distance | 0.143 m | 0.143 m | 0.115 m | **0.096 m** |

Label each frame with the expert's own chunk. A first attempt chained consecutive expert
labels along the policy's path instead. Where the policy had stalled, those chunks said
"stay", and success fell to 52% after one round.

Almost every failure goes toward the right ball and stops short of it; wrong-ball failures are
rare. The keypoint heads had the lowest offline error and the worst closed-loop success,
which is compounding error rather than missing information. Executing 8 of the 8 predicted
steps worked better than replanning every 4.

We also tried the bimanual ALOHA cube transfer (`gym-aloha`, 50 scripted demos). Frozen
features got no reward at all: the cube is only a few pixels wide in the top camera, at
224 px and at 448 px. That task needs end-to-end or at least stage-2 training.
[`examples/aloha_closed_loop.py`](examples/aloha_closed_loop.py) is kept as a starting point.

### Multimodal actions: flow-matching head

`--head flow` learns a conditional flow (rectified flow / flow matching, as in pi0 and
Diffusion Policy) from noise to the normalised action chunk. When demonstrations disagree
(pass left *or* right), regression heads average the modes, while the flow head samples one
of them. `head.sample(batch, n)` draws several candidate chunks. Model selection uses the
validation flow loss, not the error of a point estimate.

```bash
fmht train --train feats/pusht/train --head flow --epochs 100 --out runs/pusht-flow
```

### Feature-space world model (experimental)

`fmht world` fits z<sub>t+k</sub> − z<sub>t</sub> = f(z<sub>t</sub>, a<sub>t..t+k−1</sub>) on an episode store,
in the style of DINO-WM.

- `--kind ridge` and `--kind bilinear` are closed form; `bilinear` adds z ⊗ a, because the
  effect of an action depends on the state. `--kind mlp` is also available.
- `WorldModel.plan(z_now, z_goal)` runs CEM in feature space.
- Every fit reports two baselines: *copy* (nothing changes) and *mean action* (does the model
  use the action at all?).

```bash
fmht world feats/reach_random --field patch --kind bilinear --out runs/wm
```

Honest status: on 6,000 random-action toy frames with PCA-compressed DINOv2-S patch tokens,
the bilinear model cuts the copy baseline's error by 25%. Its use of the action is real but
small: error rises 10% when the action is replaced by its mean. On expert demonstrations,
the action is largely predictable from the frame, so expect no action effect there. World
models need exploratory data, and more of it than the policy heads above.

## Benchmarks

`fmht bench` writes `results.json` and `results.md`. Test accuracy (%) on CIFAR-10
(5k train / 2k test subset, 224 px, fp16 store), on a **4-vCPU cloud container with no GPU**:

| backbone (params) | extract img/s | store (5k, fp16) | ncm | knn | ridge | logreg | linear (3-lr sweep) | mlp | ep (patch 8x8) |
|---|---|---|---|---|---|---|---|---|---|
| toy-vit (random, 0.1M) | 3275 | 40 MB | 23.7 | 30.5 | 35.8 | 36.9 | 36.4 | 38.0 | 34.6 |
| clip-b32 (88M) | 41 | 374 MB | 89.2 | 91.6 | 94.0 | 93.6 | 93.5 | 93.3 | 92.4 |
| **dinov2-s (22M)** | **33** | 242 MB | 94.9 | 95.5 | 95.8 | **96.2** | 96.0 | **96.5** | 95.8 |
| siglip2-b (86M) | 11 | 484 MB | 93.2 | 94.0 | 95.7 | 95.6 | 95.5 | 95.6 | 95.8 |

Head fit times for DINOv2-S on 4 vCPUs: ncm 0.008 s · knn 0.04 s · ridge 0.09 s · logreg 1.6 s ·
linear (3 configs in parallel, 30 epochs) 1.0 s · mlp 3.3 s · ep 23 s. Extracting the 7k
images took 3.6 min (about $0.006 at $0.10/h). The store sizes include an 8x8 patch grid
for the `ep` head; with `cls,mean` only, DINOv2-S needs 7.5 MB per 5k images.

Takeaways:

- A frozen **DINOv2-S reaches 96% on CIFAR-10 from 5k labels**. Training the head takes
  seconds on a CPU, and a GPU is not needed at any stage.
- The `toy-vit` row is the random-features baseline: almost all of the accuracy comes from
  pre-training.
- Closed-form `ridge` is within 0.7 points of the best head and fits 20 to 35x faster than
  logreg or mlp.
  Run it first.
- Smaller can be better on CPU: DINOv2-S beats the 4x larger SigLIP 2-B here and extracts
  3x faster.

Reproduce:

```bash
fmht bench --backbones toy-vit,clip-b32,dinov2-s,siglip2-b --data tv:CIFAR10 \
  --heads ncm,knn,ridge,logreg,linear,mlp,ep --limit-train 5000 --limit-test 2000 --price-per-hour 0.10
```

### Few labels? Start from text (VLM backbones)

With `--text-init "a photo of a {}."` the linear head is initialised from SigLIP 2 / CLIP
text embeddings. That makes it a zero-shot classifier before any training, which then gets
fine-tuned on your labels. CIFAR-10 with SigLIP 2-B on CPU
([`examples/zero_shot_init.py`](examples/zero_shot_init.py)):

| labels | logreg | text-init linear |
|---|---|---|
| 0 | n/a | **95.2%** (zero-shot) |
| 40 (4 per class) | 90.3% | **95.4%** |

## Heads

| head | what | when |
|---|---|---|
| `ncm`, `knn` | nearest class mean / cosine k-NN | instant sanity baselines |
| `ridge` | closed form, all λ at once | the first thing to run; also regression and policy |
| `logreg` | full-batch L-BFGS with weight-decay path | strong, deterministic linear probe |
| `linear`, `mlp` | SGD, parallel sweeps, mixup / feature augmentation | best accuracy on vectors |
| `attentive` | cross-attention over patch tokens | JEPA / MAE features, spatial tasks |
| `ep` | projection-free multi-query attentive probe | attentive-probe gains at ~linear cost |
| `dense` | per-patch decoder | segmentation, depth (`--task depth`) |
| `layerfuse` | learned weighting of several layers | mid-level features matter (robotics, fine-grained) |
| `flow` | conditional flow matching over action chunks | multimodal demonstrations (policy / regression) |

### Compress, deploy

```bash
# PCA of patch tokens: fit on train, reuse on val/test. The projection travels with the head.
fmht store compress feats/seg/train feats/seg_pca/train --field patch=64
fmht store compress feats/seg/val   feats/seg_pca/val   --like feats/seg_pca/train

# one ONNX graph: preprocessed pixels -> backbone -> pooling -> [PCA] -> head
fmht export runs/pets pets_full.onnx --full     # + pets_full.onnx.json (preprocessing, task)
```

- PCA of DINOv2-S patch tokens (8×8 grid, 4,800 robot frames) to 64 dims kept 98.4% of the
  variance. The store shrank from 233 MB to 45 MB, and an `ep` policy head trained 9× faster
  (25.6 s to 2.8 s); held-out action MAE went from 0.0140 to 0.0149.
- The full ONNX export of a DINOv2-S classifier (88 MB) matched the PyTorch pipeline to
  1.5e-7 in probability in ONNX Runtime. It runs without PyTorch on a robot or edge box.
- Depth: `--task depth` with the `dense` head trains on `depth:` folders (`images/` +
  `depth/*.npy` or 16-bit PNG with `depth_scale`). It reports AbsRel, RMSE and δ<1.25.

## How it compares

|                          | fmht | timm / HF | official probe code (DINOv2, V-JEPA) | CLIP_benchmark | LeRobot |
|--------------------------|:----:|:---------:|:------------------------------------:|:--------------:|:-------:|
| persistent feature cache | ✅ resumable, content-addressed, int8 | – | – | partial | – |
| CPU-first training       | ✅ | – | – | ✅ (logreg) | – |
| many model families      | ✅ | ✅ | single family | CLIP | few |
| attentive / EP probes    | ✅ | – | ✅ (GPU) | – | – |
| robot policy heads       | ✅ | – | – | – | ✅ (end-to-end) |
| share features on the Hub | ✅ | – | – | – | – |
| cost / time benchmarks   | ✅ | – | – | – | – |

See [docs/design.md](docs/design.md) for the survey, architecture and roadmap.

## Contributing

```bash
pip install -e ".[dev]" && pytest && ruff check src tests
```

Adding a backbone means implementing `forward_tokens`. Adding a head or task is one class.
Pull requests are welcome, especially new backbone adapters, tasks (depth, keypoints),
robot dataset adapters (LeRobot) and CPU speed-ups.

## License

Apache-2.0. Model weights keep their own licences: DINOv3 and some others are gated or
non-commercial, so check the model card.
