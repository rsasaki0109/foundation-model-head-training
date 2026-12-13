import numpy as np
import pytest
import torch

import fmht
from fmht.store import FeatureStore, dequantize, quantize


@pytest.mark.parametrize("dtype,tol", [("float32", 0), ("float16", 1e-2), ("bfloat16", 3e-2), ("int8", 2e-2)])
def test_quantize_roundtrip(dtype, tol):
    x = torch.randn(10, 7, 32)
    data, scale = quantize(x, dtype)
    y = dequantize(data, dtype, scale)
    rel = (x - y).abs().max() / x.abs().max()
    assert rel <= tol + 1e-7


def test_extract_cache_hit_and_resume(tmp_path):
    src = fmht.open_source("synthetic:shapes", n=70)
    st = fmht.extract("toy-vit", src, tmp_path / "s", num_workers=0, batch_size=16, progress=False)
    assert st.complete and st.n == 70
    assert st.targets().tolist()[:4] == [0, 1, 2, 3]
    ref = st.load("cls").clone()

    # cache hit returns the same store without recomputation
    st2 = fmht.extract("toy-vit", src, tmp_path / "s", num_workers=0, batch_size=16, progress=False)
    assert st2.path == st.path and st2.meta["stats"] == st.meta["stats"]

    # simulate an interrupted run and resume
    st.meta["progress"] = 32
    st.meta["complete"] = False
    st.flush(32, complete=False)
    st3 = fmht.extract("toy-vit", src, tmp_path / "s", num_workers=0, batch_size=16, progress=False)
    assert st3.complete
    assert torch.allclose(st3.load("cls"), ref)
    assert len(st3.keys()) == 70


def test_changed_config_is_rejected(tmp_path):
    src = fmht.open_source("synthetic:shapes", n=20)
    fmht.extract("toy-vit", src, tmp_path / "s", num_workers=0, progress=False)
    with pytest.raises(FileExistsError):
        fmht.extract("toy-vit", src, tmp_path / "s", num_workers=0, progress=False, pool=["mean"])


def test_default_cache_path_is_content_addressed():
    a = fmht.extract("toy-vit", fmht.open_source("synthetic:shapes", n=20), num_workers=0, progress=False)
    b = fmht.extract(
        "toy-vit", fmht.open_source("synthetic:shapes", n=20), num_workers=0, progress=False, storage="int8"
    )
    assert a.path != b.path
    assert FeatureStore.open(a.path).fields["cls"]["dtype"] == "float16"
    assert b.fields["cls"]["dtype"] == "int8"


def test_views_and_layers(tmp_path):
    st = fmht.extract(
        "toy-vit",
        fmht.open_source("synthetic:shapes", n=24),
        tmp_path / "s",
        views=3,
        layers=[0, -1],
        pool=["cls", "patch"],
        patch_grid=2,
        num_workers=0,
        progress=False,
    )
    assert set(st.fields) == {"cls", "cls@0", "patch", "patch@0"}
    assert st.fields["patch"]["shape"] == [4, 64]
    v0, v1 = st.load("cls", 0), st.load("cls", 1)
    assert not torch.allclose(v0, v1)  # augmented view differs from the clean one


def test_predictor_matches_store(tmp_path, shapes_stores):
    tr, va = shapes_stores
    res = fmht.train(tr, va, head="linear", epochs=2, progress=False, out_dir=tmp_path / "run")
    p = fmht.Predictor.load(res.run_dir, device="cpu")
    src = fmht.open_source("synthetic:shapes", split="val", n=128)
    f = p.features([src[i].image for i in range(4)])
    assert torch.allclose(f["cls"], va.load("cls")[:4], atol=2e-2)


def test_episode_source_and_policy_extras(tmp_path):
    from fmht.data import make_reach_episodes

    root = make_reach_episodes(tmp_path / "reach", n_episodes=3, steps=6, size=32)
    src = fmht.open_source(f"episodes:{root}", chunk=4)
    assert len(src) == 18
    s = src[5]
    assert s.target.shape == (4, 2)
    assert s.extras["action_pad"].tolist() == [0, 1, 1, 1]
    st = fmht.extract("toy-vit", src, tmp_path / "s", num_workers=0, progress=False)
    assert set(st.extras) == {"episode_index", "frame_index", "action_pad", "state"}
    assert np.array_equal(st.extra("frame_index")[:6], np.arange(6))


def test_shards_merge_equals_single_run(tmp_path):
    from fmht.data import ShardSource
    from fmht.store import merge_stores

    src = fmht.open_source("synthetic:shapes", n=50)
    full = fmht.extract("toy-vit", src, tmp_path / "full", num_workers=0, progress=False)
    parts = [
        fmht.extract("toy-vit", ShardSource(src, i, 3), tmp_path / f"p{i}", num_workers=0, progress=False)
        for i in range(3)
    ]
    merged = merge_stores([p.path for p in parts], tmp_path / "merged")
    assert merged.n == 50 and merged.complete
    assert torch.allclose(merged.load("cls"), full.load("cls"))
    assert np.array_equal(merged.targets(), full.targets())
    assert merged.keys() == full.keys()
