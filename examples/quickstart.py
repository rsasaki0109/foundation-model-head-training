"""Quickstart: extract once, train many heads, predict. Runs offline in ~30 s.

python examples/quickstart.py                 # offline: random-feature toy backbone
python examples/quickstart.py dinov2-s        # a real foundation model (downloads ~90 MB)
"""

import sys

import fmht

backbone = sys.argv[1] if len(sys.argv) > 1 else "toy-vit"

# 1) Extract features once (cached and content-addressed; re-running is instant)
train = fmht.extract(
    backbone, "synthetic:shapes", split="train", pool=["cls", "mean", "patch"], patch_grid=4, views=2
)
val = fmht.extract(backbone, "synthetic:shapes", split="val", pool=["cls", "mean", "patch"], patch_grid=4)
print(train.summary())

# 2) Train several heads on the cache: seconds each on a CPU
for head, kw in [
    ("ncm", {}),
    ("ridge", {}),
    ("logreg", {}),
    ("linear", {"epochs": 30, "sweep": {"lr": [1e-3, 3e-3, 1e-2]}}),  # 3 configs in one pass
    ("ep", {"epochs": 30, "lr": 3e-3}),  # attentive probe over patch tokens
]:
    r = fmht.train(train, val, head=head, progress=False, **kw)
    print(
        f"{head:8s} val_acc={r.metrics['val_acc']:.3f}  fit={r.timings['fit_s']:.2f}s  params={r.timings['head_params']}"
    )

# 3) Save the best and run end-to-end inference on raw images
best = fmht.train(train, val, head="logreg", out_dir=f"runs/quickstart-{backbone}", progress=False)
pred = fmht.Predictor.load(best.run_dir)
images = [fmht.open_source("synthetic:shapes", split="val")[i].image for i in range(4)]
print(pred.predict(images)["label"], pred.latency())
