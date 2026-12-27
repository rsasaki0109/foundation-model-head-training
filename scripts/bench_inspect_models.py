"""Does good-only inspection need a foundation model? Same method, different feature extractors.

    python scripts/bench_inspect_models.py dinov2 visa/ --wire Insulated_wire_dataset/

Data: VisA (see scripts/bench_visa.py) and zenodo.org/records/16686806 (wires), both CC BY 4.0.
Per product: 25 good photos to learn from, 40 good and 40 defective ones to judge (seed 0), the
whole frame is judged. Every model gives a 32 x 32 grid of patches. The ResNets see 256 px, their
usual setting for this method; the others see 448 or 512 px.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODELS = ["dinov2", "deit-supervised", "resnetW50", "resnet18", "dinov2-random", "pixels"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def extractor(name: str):
    """-> (function: (1, 3, H, W) -> (1024, D), image size)"""
    if name == "pixels":
        return lambda x: F.unfold(x, 14, stride=14)[0].T, 448
    if name.startswith("resnet"):  # PatchCore's recipe: locally averaged features of two middle stages
        import timm

        arch = {"resnet18": "resnet18.a1_in1k", "resnetW50": "wide_resnet50_2.tv_in1k"}[name]
        net = timm.create_model(arch, pretrained=True, features_only=True, out_indices=(2, 3)).eval()

        def conv(x):
            a, b = (F.avg_pool2d(h, 3, 1, 1) for h in net(x))
            b = F.interpolate(b, size=a.shape[-2:], mode="bilinear")
            return torch.cat([F.normalize(a, dim=1), F.normalize(b, dim=1)], 1)[0].flatten(1).T

        return conv, 256
    from transformers import AutoConfig, AutoModel

    if name == "deit-supervised":
        vit = AutoModel.from_pretrained("facebook/deit-small-patch16-224").eval()
        return lambda x: vit(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[0, -1024:], 512
    repo = "facebook/dinov2-small"
    if name == "dinov2-random":
        vit = AutoModel.from_config(AutoConfig.from_pretrained(repo)).eval()
    else:
        vit = AutoModel.from_pretrained(repo).eval()
    return lambda x: vit(pixel_values=x).last_hidden_state[0, -1024:], 448


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("visa", type=Path)
    ap.add_argument("--products", default="pcb4,cashew,candle,macaroni1")
    ap.add_argument("--wire", type=Path)
    a = ap.parse_args()
    torch.manual_seed(0)
    net, size = extractor(a.model)

    def feats(path: Path) -> torch.Tensor:
        im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        with torch.inference_mode():
            return F.normalize(net(((x - MEAN) / STD)[None]).float(), dim=-1)

    with open(a.visa / "split_csv" / "1cls.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    sets = {}
    for c in a.products.split(","):
        kinds = (("train", "normal"), ("test", "normal"), ("test", "anomaly"))
        sets[c] = [
            [a.visa / r["image"] for r in rows if (r["object"], r["split"], r["label"]) == (c, *k)]
            for k in kinds
        ]
    if a.wire:
        dirs = (["train/PatchCore"], ["test/good"], ["test/cut_strands", "test/pulled_strands"])
        sets["wire"] = [sorted(p for d in ds for p in (a.wire / d).iterdir()) for ds in dirs]

    result = {}
    for c, files in sets.items():
        rng = np.random.default_rng(0)
        fit, good, bad = ([fs[i] for i in rng.permutation(len(fs))[:n]] for fs, n in zip(files, (25, 40, 40)))
        bank = torch.cat([feats(p) for p in fit]).T.contiguous()
        g, b = (
            np.array([(1 - (feats(p) @ bank).amax(1)).topk(5).values.mean().item() for p in ps])
            for ps in (good, bad)
        )
        d = b[:, None] - g[None]
        result[c] = round(100 * float((d > 0).mean() + 0.5 * (d == 0).mean()), 1)
        print(a.model, c, result[c], flush=True)
    print(json.dumps({a.model: result}))


if __name__ == "__main__":
    main()
