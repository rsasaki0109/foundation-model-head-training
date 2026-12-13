"""Initialise a linear head from SigLIP 2 / CLIP text embeddings (zero-shot), then fine-tune.

Useful when you have very few labels: the head starts as a zero-shot classifier.
    python examples/zero_shot_init.py
"""

import fmht
from fmht.data import SubsetSource, open_source

bb = "siglip2-b"
train = fmht.extract(bb, SubsetSource(open_source("tv:CIFAR10", split="train"), per_class=4), pool=["pooled"])
test = fmht.extract(
    bb, SubsetSource(open_source("tv:CIFAR10", split="test"), n=1000), split="test", pool=["pooled"]
)

zs = fmht.train(
    train, test, head="linear", inputs=["pooled"], text_init=["a photo of a {}."], epochs=0, progress=False
)
print("zero-shot (no training)", zs.metrics["val_acc"])
ft = fmht.train(
    train,
    test,
    head="linear",
    inputs=["pooled"],
    text_init=["a photo of a {}."],
    epochs=20,
    lr=1e-4,
    progress=False,
)
print("40 labels + text init   ", ft.metrics["val_acc"])
lp = fmht.train(train, test, head="logreg", inputs=["pooled"], progress=False)
print("40 labels, logreg       ", lp.metrics["val_acc"])
