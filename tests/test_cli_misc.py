import json

import pytest
from typer.testing import CliRunner

import fmht
from fmht.backbones import pool_tokens, resolve
from fmht.backbones.base import TokenOutput
from fmht.cli import app

runner = CliRunner()


def test_resolve_names():
    assert resolve("dinov2-s")[:2] == ("hf", "facebook/dinov2-small")
    assert resolve("timm:convnext_tiny")[:2] == ("timm", "convnext_tiny")
    assert resolve("facebook/dinov2-base")[:2] == ("hf", "facebook/dinov2-base")
    with pytest.raises(KeyError):
        resolve("nope")


def test_pool_tokens_prefix_inference():
    import torch

    b, d, g = 2, 8, 4
    h = torch.randn(b, 1 + 4 + g * g, d)  # CLS + 4 registers + patches (DINOv2-reg / DINOv3 layout)
    out = TokenOutput(hidden=[h], layers=[11], grid=(g, g))
    f = pool_tokens(out, ["cls", "mean", "patch", "max"], 11, patch_grid=2)
    assert torch.equal(f["cls"], h[:, 0])
    assert torch.allclose(f["mean"], h[:, 5:].mean(1))
    assert f["patch"].shape == (b, 4, d)
    no_cls = TokenOutput(hidden=[h[:, 5:]], layers=[11], grid=(g, g))  # JEPA/SigLIP: no CLS
    f2 = pool_tokens(no_cls, ["cls", "pooled"], 11)
    assert torch.allclose(f2["cls"], h[:, 5:].mean(1))


def test_register_custom_backbone():
    from fmht.backbones.toy import ToyBackbone

    fmht.register_backbone("my-tiny", lambda **kw: ToyBackbone(dim=32, **kw))
    st = fmht.extract("my-tiny", fmht.open_source("synthetic:shapes", n=8), num_workers=0, progress=False)
    assert st.field_dim("cls") == 32


def test_cli_end_to_end(tmp_path):
    out = tmp_path / "feats"
    r = runner.invoke(
        app,
        [
            "extract",
            "toy-vit",
            "synthetic:shapes",
            "--split",
            "train,val",
            "--out",
            str(out),
            "--workers",
            "0",
            "--limit",
            "64",
        ],
    )
    assert r.exit_code == 0, r.output
    run = tmp_path / "run"
    r = runner.invoke(
        app,
        [
            "train",
            "--train",
            str(out / "train"),
            "--val",
            str(out / "val"),
            "--head",
            "linear",
            "--epochs",
            "2",
            "--sweep",
            "lr=1e-3,1e-2",
            "--out",
            str(run),
        ],
    )
    assert r.exit_code == 0, r.output
    assert (run / "head.safetensors").exists()
    r = runner.invoke(app, ["eval", str(run), str(out / "val")])
    assert r.exit_code == 0 and "acc" in r.output
    img = tmp_path / "x.png"
    fmht.open_source("synthetic:shapes", n=1)[0].image.save(img)
    r = runner.invoke(app, ["predict", str(run), str(img)])
    assert r.exit_code == 0 and "x.png" in r.output
    r = runner.invoke(app, ["store", "info", str(out / "train")])
    assert r.exit_code == 0 and json.loads(r.output)["n"] == 64
    assert runner.invoke(app, ["models"]).exit_code == 0
    assert runner.invoke(app, ["heads"]).exit_code == 0


def test_recipe(tmp_path):
    from fmht.recipe import run_recipe

    rep = run_recipe(
        {
            "name": "t",
            "backbone": "toy-vit",
            "data": "synthetic:shapes",
            "splits": {"train": "train", "test": "val"},
            "limit": 64,
            "extract": {"num_workers": 0},
            "heads": [{"head": "ridge"}, {"head": "linear", "epochs": 2}],
            "out": str(tmp_path / "r"),
        },
        progress=False,
    )
    assert len(rep["rows"]) == 2
    assert (tmp_path / "r" / "results.md").exists()


def test_bench_and_estimate(tmp_path):
    from fmht.bench import benchmark, estimate

    rep = benchmark(
        ["toy-vit"],
        "synthetic:shapes",
        ["ncm", "ridge"],
        test_split="val",
        limit_train=64,
        limit_test=32,
        out_dir=tmp_path / "b",
        progress=False,
        price_per_hour=0.1,
    )
    assert len(rep["rows"]) == 2 and "test_acc" in rep["rows"][0]
    est = estimate("toy-vit", images=1000, seconds=0.2, batch_size=4)
    assert est["images_per_sec"] > 0 and est["hours"] >= 0
