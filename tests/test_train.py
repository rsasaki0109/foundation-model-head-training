import numpy as np
import pytest
import torch

import fmht
from fmht.heads import HEADS, SOLVERS


@pytest.mark.parametrize("head", ["linear", "mlp", "attentive", "ep", "layerfuse"])
def test_sgd_heads_beat_chance(shapes_stores, head):
    tr, va = shapes_stores
    kw = {"inputs": ["cls"]} if head == "layerfuse" else {}
    res = fmht.train(tr, va, head=head, epochs=15, lr=3e-3, progress=False, **kw)
    assert res.metrics["val_acc"] > 0.30  # 4 classes -> chance 0.25
    assert res.timings["head_params"] > 0


@pytest.mark.parametrize("head", sorted(SOLVERS))
def test_solvers(shapes_stores, head):
    tr, va = shapes_stores
    res = fmht.train(tr, va, head=head, progress=False)
    assert res.metrics["val_acc"] > 0.30
    assert res.sweep and "val" in res.sweep[0]


def test_parallel_sweep_selects_best(shapes_stores):
    tr, va = shapes_stores
    res = fmht.train(tr, va, head="linear", epochs=5, sweep={"lr": [1e-5, 3e-3]}, progress=False)
    assert len(res.sweep) == 2
    chosen = [r for r in res.sweep if r["selected"]][0]
    assert chosen["val_acc"] == max(r["val_acc"] for r in res.sweep)
    assert res.metrics["val_acc"] == pytest.approx(chosen["val_acc"])


def test_feature_aug_and_mixup(shapes_stores):
    tr, va = shapes_stores
    res = fmht.train(
        tr,
        va,
        head="linear",
        epochs=5,
        feature_aug={"noise": 0.1, "mixup": 0.2, "dropout": 0.1},
        progress=False,
    )
    assert 0 <= res.metrics["val_acc"] <= 1


def test_val_split_when_no_val_store(shapes_stores):
    tr, _ = shapes_stores
    res = fmht.train(tr, head="ridge", val_fraction=0.25, progress=False)
    assert res.timings["train_samples"] == 192


def test_memmap_path_equals_ram_path(shapes_stores):
    tr, va = shapes_stores
    a = fmht.train(tr, va, head="ridge", in_memory=True, progress=False)
    b = fmht.train(tr, va, head="ridge", in_memory=False, progress=False)
    assert a.metrics["val_acc"] == pytest.approx(b.metrics["val_acc"])


def test_save_load_roundtrip(tmp_path, shapes_stores):
    tr, va = shapes_stores
    for head in ["mlp", "ep", "knn", "ridge"]:
        res = fmht.train(tr, va, head=head, epochs=2, progress=False, out_dir=tmp_path / head)
        h, task, cfg = fmht.load_head(res.run_dir)
        from fmht.train import FeatureData

        data = FeatureData(va, [n for n in cfg["inputs"]])
        m = fmht.evaluate_head(h, task, data)
        assert m["acc"] == pytest.approx(res.metrics["val_acc"], abs=1e-6)


def test_fusion_of_two_stores(tmp_path):
    src = fmht.open_source("synthetic:shapes", n=96)
    a = fmht.extract("toy-vit", src, tmp_path / "a", num_workers=0, progress=False)
    b = fmht.extract("toy-vit", src, tmp_path / "b", num_workers=0, progress=False, pool=["mean"], layers=[0])
    res = fmht.train([a, b], head="ridge", progress=False)
    assert res.inputs == ["cls", "mean", "s1.mean@0"]


def test_regression_and_multilabel_tasks(tmp_path):
    from fmht.data import ArraySource

    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 255, (64, 32, 32, 3), dtype=np.uint8)
    bright = imgs.mean((1, 2, 3)) / 255.0
    reg = ArraySource(
        imgs, np.stack([bright, bright**2], 1).astype(np.float32), {"task": "regression"}, name="reg"
    )
    st = fmht.extract("toy-vit", reg, tmp_path / "r", num_workers=0, progress=False)
    res = fmht.train(st, head="ridge", progress=False)
    assert "val_r2" in res.metrics
    ml = ArraySource(
        imgs,
        (rng.random((64, 3)) > 0.5).astype(np.float32),
        {"task": "multilabel", "classes": ["a", "b", "c"]},
        name="ml",
    )
    st2 = fmht.extract("toy-vit", ml, tmp_path / "m", num_workers=0, progress=False)
    res2 = fmht.train(st2, head="linear", epochs=3, progress=False)
    assert "val_mAP" in res2.metrics


def test_segmentation_dense_head(tmp_path):
    from PIL import Image

    from fmht.data import ArraySource

    rng = np.random.default_rng(0)
    imgs, masks = [], []
    for _ in range(48):
        im = np.zeros((64, 64, 3), np.uint8)
        m = np.zeros((16, 16), np.int64)
        x = rng.integers(0, 32)
        im[:, x : x + 32] = 255
        m[:, x // 4 : x // 4 + 8] = 1
        imgs.append(Image.fromarray(im))
        masks.append(m)
    src = ArraySource(imgs, np.stack(masks), {"task": "segmentation", "classes": ["bg", "fg"]}, name="seg")
    st = fmht.extract("toy-vit", src, tmp_path / "s", pool=["patch"], num_workers=0, progress=False)
    res = fmht.train(st, head="dense", epochs=20, lr=1e-2, progress=False)
    assert res.metrics["val_miou"] > 0.4


def test_policy_with_history_and_runner(tmp_path):
    from fmht.data import make_reach_episodes
    from fmht.predict import PolicyRunner, Predictor

    root = make_reach_episodes(tmp_path / "reach", n_episodes=6, steps=10, size=48)
    st = fmht.extract("toy-vit", f"episodes:{root}", tmp_path / "s", num_workers=0, progress=False)
    res = fmht.train(st, head="mlp", epochs=5, history=2, progress=False, out_dir=tmp_path / "run")
    assert "state" in res.inputs and "cls~h2" in res.inputs
    assert res.task.name == "policy"
    runner = PolicyRunner(Predictor.load(res.run_dir, device="cpu"), execute=2)
    src = fmht.open_source(f"episodes:{root}")
    s = src[0]
    chunk = runner.step(s.image, s.extras["state"])
    assert chunk.shape == (8, 2)
    a1 = runner.act(s.image, s.extras["state"])
    assert a1.shape == (2,)


def test_head_registry_consistency():
    for name in HEADS:
        assert name in fmht.heads.HEAD_INFO
    for name in SOLVERS:
        assert name in fmht.heads.HEAD_INFO


def test_onnx_export(tmp_path, shapes_stores):
    pytest.importorskip("onnx")
    tr, va = shapes_stores
    res = fmht.train(tr, va, head="mlp", epochs=1, progress=False, out_dir=tmp_path / "run")
    p = fmht.Predictor.load(res.run_dir, device="cpu")
    out = p.export_onnx(tmp_path / "h.onnx")
    assert out.exists() and out.stat().st_size > 0
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(str(out))
    feeds = {n: np.zeros((2, *p.head.inputs[n]), np.float32) for n in p.head.inputs}
    y = sess.run(None, feeds)[0]
    ref = p.head({k: torch.from_numpy(v) for k, v in feeds.items()}).detach().numpy()
    assert np.allclose(y, ref, atol=1e-4)


def test_vector_heads_flatten_patch_inputs(shapes_stores):
    tr, va = shapes_stores
    res = fmht.train(tr, va, head="ridge", inputs=["patch"], progress=False)
    assert res.head.vector_dim == 16 * 64  # 4x4 grid x dim, not silently dropped
    assert res.metrics["val_acc"] > 0.3
