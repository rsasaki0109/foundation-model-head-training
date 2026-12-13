import pytest
import torch


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FMHT_CACHE", str(tmp_path / "cache"))
    torch.set_num_threads(2)
    yield


@pytest.fixture
def shapes_stores(tmp_path):
    import fmht

    kw = dict(pool=["cls", "mean", "patch"], patch_grid=4, num_workers=0, progress=False)
    tr = fmht.extract(
        "toy-vit",
        fmht.open_source("synthetic:shapes", split="train", n=256),
        tmp_path / "tr",
        split="train",
        views=2,
        **kw,
    )
    va = fmht.extract(
        "toy-vit",
        fmht.open_source("synthetic:shapes", split="val", n=128),
        tmp_path / "va",
        split="val",
        **kw,
    )
    return tr, va
