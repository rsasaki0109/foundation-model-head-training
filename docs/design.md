# Design notes: why fmht exists and how it is built

## 1. The problem

Foundation vision models (DINOv2/v3, I-JEPA/V-JEPA 2, SigLIP 2, CLIP, RADIO, ...) produce
features that are good enough that, for most downstream tasks, **a small head on frozen
features gets most of the accuracy of full fine-tuning**. The expensive part, the backbone
forward pass, only depends on the image and not on the head. Still, typical training code
runs it again for every epoch and every hyper-parameter trial. That is why most of this
work assumes a GPU.

If you run the backbone **once**, store the outputs, and do everything else on the cache,
the cost changes completely:

| | on-the-fly (typical) | fmht |
|---|---|---|
| backbone forward passes | epochs x trials x N | views x N (once, resumable) |
| head training | GPU minutes to hours | CPU seconds to minutes |
| trying a new head or task | re-run everything | reuse the cache |
| sharing | share code and hope | share the feature store (HF Hub) |

Measured on a 4-vCPU cloud container: DINOv2-S extracts 33 img/s at 224 px. That is
about 2.8 M images per day, enough to featurise ImageNet-1k in about 11 hours. Frozen
DINOv2-S plus `logreg` reaches 96.2% on CIFAR-10 from 5k labels with 1.6 s of head
training (see `docs/benchmarks/`). After that, every head trains in seconds.

## 2. Related work and the gap

| Project / paper | What it does | What is missing for this use case |
|---|---|---|
| timm, HF `transformers`, open_clip | model zoos and forward passes | no cache, head zoo or training loop |
| DINOv2 linear eval, V-JEPA attentive probe eval | official probing protocols | GPU, on-the-fly features, single-model code |
| VISSL, mmpretrain, solo-learn, lightly | SSL pre-training plus evaluation | GPU-centric; evaluation recomputes features |
| CLIP_benchmark | zero-shot and linear-probe CLIP benchmarks | CLIP-only and benchmark-only; no reusable store, robotics or deployment |
| FiftyOne Brain, clip-retrieval | compute embeddings for search and visualisation | no supervised heads, tasks or benchmarks |
| LeRobot | end-to-end robot policy training | frozen-feature caching is not a first-class workflow; GPU-oriented |
| Theia, RADIO / C-RADIO | distil several VFMs into one backbone | models, not a training framework (supported here as backbones) |
| **LOFF-TA** (arXiv 2410.02527) | train on cached features with tensor augmentations; reports up to 37x faster training | research code; inspired `FeatureAugment` |
| **Efficient Probing** (Psomas et al., ICLR 2026) | lightweight multi-query attentive probe that beats linear probing, especially for MIM/JEPA | names cached-feature probing as future work; inspired the `ep` head |
| Frozen DINOv3 / SigLIP 2 in robot policies (DINOv3-Diffusion Policy, VLA studies, 2025-26) | frozen VFM encoders stay competitive for visuomotor control | no tooling for cheap frozen-feature policy learning |

**The gap:** no tool treats the *feature cache* as the central object. That means no tool
that makes it content-addressed, resumable, compact and shareable, and puts a CPU-first
head zoo, benchmarks and deployment on top of it.

## 3. Design principles

1. **Extraction and training are separate programs** that communicate only through a
   feature store on disk. Extraction is slow, resumable and shareable. Training is fast and
   repeatable.
2. **The cache key is the truth.** `hash(backbone spec, value-affecting extraction config,
   dataset fingerprint)`. The same command is a cache hit. A changed resolution, pooling or
   dtype can never silently reuse stale features.
3. **CPU first, GPU friendly.** All defaults are tuned for a 4 to 16 core machine. CUDA and
   MPS are used automatically for extraction when available.
4. **Each new backbone, head or task is a small, local change.** Adapters only return token
   sequences. Pooling, naming, storage and inference are shared.
5. **Robotics is a first-class citizen, not an example.** Episodes, action chunks, frame
   history, episode-grouped splits, closed-loop runner and latency measurement are built in.

## 4. Architecture

```
            ┌────────────── extraction (once, resumable, GPU optional) ──────────────┐
 Source ──► Preprocessor ──► Backbone.forward_tokens ──► pool_tokens ──► quantize ──► FeatureStore
 (folder,     (picklable,      (HF / timm / open_clip /   (cls, mean,     (fp16/bf16/   meta.json
  csv, tv,     worker-side)     toy / py: custom)          pooled, patch    int8 + per-   fields/*.npy (V,N,...)
  hf, seg,                                                 grid, layers)    vector scale) extras/*.npy
  episodes)                                                                              targets.npy
            └─────────────────────────────────────────────────────────────────────────┘
                                                │  (push/pull via HF Hub)
            ┌──────────────── training (seconds to minutes on CPU) ───────────────────┐
 FeatureStore(s) ──► FeatureData ──► FeatureAugment ──► Head(s) ──► Task.loss/metrics
   (fusion of        (RAM in storage    (noise, dropout,    linear/mlp/attentive/ep/dense/
    several           dtype or memmap,   mixup, token drop,  layerfuse  -- parallel sweep
    backbones)        random view/epoch) grid flip)          ridge/logreg/ncm/knn -- solvers
            └─────────────────────────────────────────────────────────────────────────┘
                                                │
 run dir: head.safetensors + config.json (backbone spec, pooling, task state, normalisation)
                                                │
 Predictor (images → backbone → head → labels/actions) · PolicyRunner · ONNX export · latency
```

### 4.1 Backbone abstraction

An adapter implements `forward_tokens(pixels, layers) -> TokenOutput(hidden, grid, pooled)`.
The number of prefix tokens (CLS plus registers) is **inferred** as
`tokens - grid_h * grid_w`. That is why DINOv2 (1 prefix token), DINOv2-registers and
DINOv3 (5), SigLIP / I-JEPA / V-JEPA 2 (0) and CLIP (1) all work through one Hugging Face
adapter, and new checkpoints usually work without code changes.

### 4.2 Pooling

`cls`, `mean`, `max`, `pooled` (the model's own global embedding: SigLIP MAP head, CLIP
projection, RADIO summary) and `patch`. `patch` is adaptive-average-pooled to a
`patch_grid x patch_grid` grid. This is the main memory knob: DINOv2 at 224 px has 256
tokens, and an 8x8 grid stores 4x less while keeping enough spatial detail for attentive
and dense heads. Multi-layer features are stored as `cls@8`, `patch@8`, and so on.

### 4.3 Feature store

Plain `.npy` files, memory-mapped:

- zero-copy reads, so training streams stores that are larger than RAM;
- readable from NumPy, Julia, Rust and others, and uploadable to the HF Hub without
  conversion;
- int8 uses a symmetric per-vector absmax scale (about 4x smaller than fp32, relative
  error under 1%);
- several **views** per image: view 0 is clean, views 1 and up are deterministic
  augmentations (random resized crop, flip, colour jitter). During training, each epoch
  samples one view per image, which recovers most of the benefit of online augmentation
  without running the backbone again.

### 4.4 Training engine

- `FeatureData` keeps tensors in their **storage dtype** in RAM and decodes per batch.
  There is no DataLoader and no per-sample Python.
- **Parallel sweeps.** Every hyper-parameter combination trains in the same pass over the
  data. Each batch is gathered, decoded and augmented once, and the best combination on
  validation is kept. This generalises the DINOv2 trick of training many linear
  classifiers at once.
- **Solvers.** Ridge solves for all regularisation strengths from one eigendecomposition.
  Logreg uses full-batch L-BFGS over a warm-started weight-decay path. NCM and k-NN need no
  training. These are the right first thing to run on a CPU: deterministic, seconds-long,
  and with no learning-rate tuning.
- Inputs are standardised with training statistics stored as buffers, so a saved head is
  self-contained.
- Without a validation store, a validation split is held out. For robot data the split is
  **grouped by episode**, so frames of the same trajectory never leak across the split.

### 4.5 Heads

| head | input | params | notes |
|---|---|---|---|
| ncm / knn | vectors | 0 to C·D | instant baselines (DINO k-NN protocol) |
| ridge / logreg | vectors | C·D | closed-form or convex, no tuning |
| linear / mlp | vectors (+ extras such as robot state) | C·D / ~0.5M | SGD, sweeps, mixup |
| layerfuse | multi-layer vectors | C·D + L | learns which layers matter |
| attentive | patch tokens | ~D² | V-JEPA / AIM-style cross-attention probe |
| ep | patch tokens | ~D + C·D | projection-free multi-query attention, ~linear cost |
| dense | patch tokens | C·D | segmentation, upsampled logits |

### 4.6 Tasks

classification, multilabel, regression (standardised targets), **policy** (action chunks,
per-dimension normalisation, padding mask, `action_mae` of the action executed now), and
segmentation (mIoU). A task is about 40 lines: `fit`, `loss`, `metrics`, `postprocess`.

### 4.7 Robotics and Physical AI

- `lerobot:` source: LeRobot datasets (v3.0 multi-episode files and v2.x per-episode files,
  video or image features) read with pyarrow + PyAV, without depending on `lerobot`.
  Episodes are decoded one at a time and cached (LRU). Frames are matched to rows by
  timestamp inside the episode's window of the shared mp4.
- `episodes:` source: one `.npz` per episode (`images`, `actions`, optional `state`).
  Every frame becomes a sample whose target is the next *H* actions (action chunking).
- `history=k` stacks the features of the previous *k* frames (velocity information) without
  storing anything twice.
- `PolicyRunner` reproduces the training-time history online and supports receding-horizon
  execution (`act`).
- `fmht latency` reports end-to-end ms and Hz on the target CPU, so you can pick a backbone
  that fits the control rate.
- Demonstrations need recovery data. The toy `reach` generator injects DART-style noise
  into executed actions. Without it, a frozen-feature BC policy reached only about half the
  goals in closed loop. With it, the policy reached nearly all of them (final distance 0.35 to 0.02).
- Language-aligned backbones (SigLIP 2) and agglomerative backbones (RADIO) make it easy to
  test which representation suits a given manipulation task.

## 5. CPU performance playbook

1. `fmht estimate <backbone> --images N` before committing to a multi-day run.
2. Resolution is the biggest lever: ViT cost is roughly quadratic in tokens.
   `--image-size 160` is about 2x faster than 224.
3. `--precision bf16` on CPUs with AVX512-BF16 or AMX (`fmht doctor` reports this).
4. `--storage int8 --patch-grid 8` to keep patch-token stores small.
5. Train `ridge` / `logreg` first, then `linear` / `mlp` with a parallel `--sweep`, and only
   then the patch-token heads.
6. For several cheap machines: extract disjoint subsets (`SubsetSource`) or splits on each
   machine and share the stores over the Hub.

## 6. Roadmap

Done:

- `--shard i/n` extraction plus `fmht store merge` for multi-machine extraction
- PCA compression of patch tokens (`fmht store compress`); the projection is stored with the
  head and applied at inference
- language-conditioned policies (`task_onehot` from LeRobot `task_index` or per-episode
  `task` strings); flow-matching policy head (`--head flow`)
- feature-space world model (`fmht world`: z<sub>t+k</sub> from z<sub>t</sub> and actions, ridge or
  MLP, with CEM planning; DINO-WM style)
- depth task (dense regression) and `depth:` folder source
- full ONNX export (`fmht export --full`: pixels to output in one graph)
- in-browser demo (GitHub Pages): DINOv2-S via ONNX Runtime Web, heads in JavaScript, export
  to an fmht run directory
- stage 2: LoRA on the blocks above a cached intermediate layer (`--pool tokens`,
  `fmht finetune`), initialised from the best cached-feature head and merged for inference

Next:

- product quantisation of patch tokens; multi-camera fusion head with learned camera weights
- text-embedding task conditioning (SigLIP text tower) so policies generalise to new phrasings
- keypoint tasks; video-clip sources for V-JEPA 2
- torchao int8 / int4 backbone quantisation; OpenVINO export
