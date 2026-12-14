"""Stage 2: LoRA fine-tuning of the top blocks from cached intermediate tokens."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from typer.testing import CliRunner

import fmht
from fmht.cli import app
from fmht.data import ArraySource
from fmht.finetune import LoRALinear, add_lora, finetune, merge_lora
from fmht.predict import Predictor, backbone_from_spec

KW = dict(num_workers=0, progress=False)


def _images(n, seed=0):
    # label = whether the left or the right half is brighter: a spatial cue
    rng = np.random.default_rng(seed)
    ims, ys = [], []
    for _ in range(n):
        a = rng.integers(0, 255, (32, 32, 3)).astype(np.float32) * 0.5
        y = int(rng.integers(0, 2))
        a[:, :16] += 60 * (1 - y)
        a[:, 16:] += 60 * y
        ims.append(Image.fromarray(a.clip(0, 255).astype(np.uint8)))
        ys.append(y)
    return ims, np.array(ys)


def test_lora_linear_merge_is_exact():
    torch.manual_seed(0)
    lin = nn.Linear(8, 5)
    lora = LoRALinear(lin, rank=2, alpha=4)
    nn.init.normal_(lora.lora_b)
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), lora.merged()(x), atol=1e-5)
    assert not lin.weight.requires_grad


def test_add_lora_skips_mha_out_proj():
    blk = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True)
    added = add_lora([blk], rank=2)
    assert len(added) == 2  # linear1, linear2; self_attn.out_proj is read as raw weights
    x = torch.randn(2, 5, 16)
    blk.eval()
    for a in added:
        nn.init.normal_(a.lora_b)
    with torch.no_grad():
        y = blk(x)
        merge_lora([blk])
        assert torch.allclose(y, blk(x), atol=1e-5)


def test_forward_from_reconstructs_final_tokens(tmp_path):
    bb = fmht.load_backbone("toy-vit")
    px = bb.preprocess(_images(2)[0])
    with torch.no_grad():
        last = bb.normalize_layers([-1])[0]
        tok = bb.forward_tokens(px, [last - 1, last])
        rebuilt = bb.forward_from(tok.hidden[0], last)
    assert torch.allclose(rebuilt, tok.hidden[1], atol=1e-5)


def test_finetune_end_to_end(tmp_path):
    ims, y = _images(160)
    src = ArraySource(ims, y, {"task": "classification"}, name="halves")
    full = fmht.extract("toy-vit", src, tmp_path / "full", pool=["cls", "mean"], **KW)
    run = tmp_path / "run"
    fmht.train(full, head="linear", epochs=5, progress=False, out_dir=run)
    last = full.backbone["num_layers"] - 1
    tok = fmht.extract("toy-vit", src, tmp_path / "tok", pool=["tokens"], layers=[last - 1], **KW)
    assert any(f.startswith("tokens") for f in tok.fields)

    m = finetune(run, tok, tmp_path / "ft", epochs=3, lr=3e-3, head_lr=1e-3, batch_size=32, progress=False,
                 save_epochs=True)
    assert m["after"]["val_acc"] >= m["before"]["val_acc"]
    assert Predictor.load(tmp_path / "ft" / "epoch2").config["lora"]["best_epoch"] == 2
    assert m["timings"]["lora_params"] > 0

    # the fine-tuned run is a normal run: Predictor merges the adapters into the backbone and
    # reproduces the fine-tuning forward pass (tokens -> LoRA blocks -> pooling -> head)
    pred = Predictor.load(tmp_path / "ft")
    assert pred.config["lora"]["start"] == last
    test_ims = ims[:8]
    probs = pred.predict(test_ims)["probs"]

    # reference: plain backbone up to the cached layer, then the *unmerged* LoRA blocks
    from safetensors.torch import load_file

    from fmht.backbones import pool_tokens
    from fmht.finetune import LoRALinear as _L

    spec = pred.config["features"]["backbone"]
    bb = backbone_from_spec(spec).eval()
    with torch.no_grad():
        px = bb.preprocess(test_ims)
        mid = bb.forward_tokens(px, [last - 1])
        blocks = bb.top_blocks(last)
        add_lora(blocks, pred.config["lora"]["rank"], pred.config["lora"]["alpha"])
        state = load_file(str(tmp_path / "ft" / "lora.safetensors"))
        for k, blk in enumerate(blocks):
            for name, mod in blk.named_modules():
                if isinstance(mod, _L):
                    mod.lora_a.copy_(state[f"{k}.{name}.lora_a"])
                    mod.lora_b.copy_(state[f"{k}.{name}.lora_b"])
        h = bb.forward_from(mid.hidden[0], last)
        mid.hidden, mid.layers = [h], [last]
        feats = pool_tokens(mid, ["cls", "mean"], last)
        ref = pred.head({k: v.float() for k, v in feats.items()}).softmax(-1)
    assert torch.allclose(probs, ref, atol=1e-4)
    print(m["before"], m["after"])


def test_cli_finetune(tmp_path):
    ims, y = _images(64)
    src = ArraySource(ims, y, {"task": "classification"}, name="halves")
    full = fmht.extract("toy-vit", src, tmp_path / "full", **KW)
    fmht.train(full, head="mlp", epochs=2, progress=False, out_dir=tmp_path / "run")
    last = full.backbone["num_layers"] - 1
    tok = fmht.extract("toy-vit", src, tmp_path / "tok", pool=["tokens"], layers=[last - 1], **KW)
    r = CliRunner().invoke(app, ["finetune", str(tmp_path / "run"), str(tok.path), "--out", str(tmp_path / "ft"),
                                 "--epochs", "1", "--batch-size", "16", "--save-epochs"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "ft" / "lora.safetensors").exists()
    assert (tmp_path / "ft" / "epoch1" / "lora.safetensors").exists()
