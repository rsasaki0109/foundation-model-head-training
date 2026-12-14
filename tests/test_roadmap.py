"""Flow-matching policy head, language conditioning, world model, PCA, depth, full ONNX export."""

import math

import numpy as np
import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

import fmht
from fmht.cli import app
from fmht.data import ArraySource, EpisodeSource, make_reach_episodes
from fmht.predict import PolicyRunner, Predictor
from fmht.store import FeatureStore, compress_store
from fmht.train.data import FeatureData
from fmht.world import WorldModel, fit_world_model

KW = dict(num_workers=0, progress=False)


def _noise_images(n, size=32, seed=0):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)) for _ in range(n)]


def test_flow_head_keeps_modes_that_regression_averages(tmp_path):
    # the same observation is labelled +1 or -1 at random: a bimodal conditional distribution
    rng = np.random.default_rng(0)
    y = rng.choice([-1.0, 1.0], size=(192, 1)).astype(np.float32)
    src = ArraySource(_noise_images(1) * 192, y, {"task": "regression"}, name="bimodal")
    st = fmht.extract("toy-vit", src, tmp_path / "s", **KW)
    mlp = fmht.train(st, head="ridge", progress=False)
    flow = fmht.train(st, head="flow", epochs=60, lr=3e-3, progress=False, out_dir=tmp_path / "run",
                      head_kwargs={"hidden": 128, "steps": 8})
    batch = FeatureData(st, ["cls", "mean"]).get(np.arange(64))
    with torch.no_grad():
        reg = mlp.task.denorm(mlp.head.eval()(batch)).flatten()
    samples = flow.task.denorm(flow.head.eval().sample(batch, n=8).reshape(-1, 1)).flatten()
    assert reg.abs().mean() < 0.5  # regression collapses onto the mean of the two modes
    assert samples.abs().mean() > 0.6  # flow samples land near +-1
    assert (samples > 0.3).float().mean() > 0.2 and (samples < -0.3).float().mean() > 0.2
    p = Predictor.load(tmp_path / "run", device="cpu")  # saved hyper-parameters round-trip
    assert p.head.steps == 8
    assert p.predict([_noise_images(1, seed=5)[0]])["output"].shape == (1, 1)


def test_flow_head_policy_with_padding(tmp_path):
    root = make_reach_episodes(tmp_path / "reach", n_episodes=6, steps=10, size=48)
    st = fmht.extract("toy-vit", f"episodes:{root}", tmp_path / "s", **KW)
    res = fmht.train(st, head="flow", epochs=3, progress=False)
    assert np.isfinite(res.metrics["val_action_mae"])


def test_language_conditioned_policy(tmp_path):
    root = make_reach_episodes(tmp_path / "reach", n_episodes=8, steps=8, size=48, goals=2)
    st = fmht.extract("toy-vit", EpisodeSource(root, chunk=4), tmp_path / "s", **KW)
    tasks = st.meta["dataset"]["meta"]["tasks"]
    assert tasks == ["reach the green dot", "reach the red dot"]
    res = fmht.train(st, head="mlp", epochs=3, progress=False, out_dir=tmp_path / "run")
    assert "task_onehot" in res.inputs
    assert res.task.cfg["instructions"] == tasks

    p = Predictor.load(tmp_path / "run", device="cpu")
    s = fmht.open_source(f"episodes:{root}")[0]
    a_red = p.predict([s.image], extras={"state": s.extras["state"]}, task="reach the red dot")["actions"]
    a_green = p.predict([s.image], extras={"state": s.extras["state"]}, task=0)["actions"]
    assert a_red.shape == (1, 4, 2) and not torch.allclose(a_red, a_green)
    with pytest.raises(ValueError):
        p.predict([s.image], extras={"state": s.extras["state"]})  # instruction required
    with pytest.raises(ValueError):
        p.predict([s.image], extras={"state": s.extras["state"]}, task="dance")
    runner = PolicyRunner(p, execute=2)
    assert runner.act(s.image, s.extras["state"], task="reach the red dot").shape == (2,)


def test_task_onehot_is_remapped_by_instruction_text(tmp_path):
    root = make_reach_episodes(tmp_path / "reach", n_episodes=8, steps=4, size=32, goals=2)
    full = EpisodeSource(root, chunk=2)
    red = [i for i, t in enumerate(full.ep_task) if full.tasks[t] == "reach the red dot"]
    sub = EpisodeSource(root, chunk=2, episodes=red)  # its own task table has only one entry
    assert sub.tasks == ["reach the red dot"]
    st = fmht.extract("toy-vit", sub, tmp_path / "sub", **KW)
    d = FeatureData(st, ["cls"], extras=["task_index"], tasks=full.tasks)
    oh = d.get(np.arange(len(d)))["task_onehot"]
    assert oh.shape[1] == 2 and torch.all(oh[:, full.tasks.index("reach the red dot")] == 1)


def _linear_episode_store(path, n_eps=12, steps=15, seed=0):
    """Store whose 'feature' is a fixed random lift of the agent position: z' = z + W a."""
    rng = np.random.default_rng(seed)
    lift = rng.normal(size=(2, 16)).astype(np.float32)
    zs, acts, eps, frs = [], [], [], []
    for e in range(n_eps):
        pos = rng.uniform(0.2, 0.8, 2)
        for f in range(steps):
            a = rng.uniform(-0.05, 0.05, 2)
            zs.append(pos @ lift)
            acts.append(np.stack([a, a]))
            eps.append(e)
            frs.append(f)
            pos = pos + a
    n = len(zs)
    st = FeatureStore.create(
        path, n=n, views=1, fields={"cls": ((16,), "float32")}, meta={"backbone": {"name": "synthetic"}},
        targets=((2, 2), "float32"),
        extras={"episode_index": ((), "int64"), "frame_index": ((), "int64")},
    )
    st.write(0, 0, {"cls": torch.tensor(np.stack(zs))}, np.stack(acts).astype(np.float32),
             {"episode_index": np.array(eps), "frame_index": np.array(frs)})
    st.flush(n, complete=True)
    return st, lift


def test_world_model_learns_action_effects_and_plans(tmp_path):
    st, lift = _linear_episode_store(tmp_path / "s")
    wm, m = fit_world_model(st, field="cls", horizon=1, out_dir=tmp_path / "wm")
    assert m["val_mse_vs_copy"] < 0.05  # far better than "nothing changes"
    assert m["val_mse_mean_action"] > 5 * m["val_mse"]  # and it relies on the action
    wm2 = WorldModel.load(tmp_path / "wm")
    z = st.load("cls")[:4]
    a = torch.from_numpy(st.targets()[:4, 0])
    assert torch.allclose(wm.predict(z, a), wm2.predict(z, a), atol=1e-5)
    # plan: move the agent by (+0.08, -0.04) in 2 steps, judged in feature space only
    z0 = z[0].numpy()
    goal = z0 + np.array([0.08, -0.04], np.float32) @ lift
    plan = wm.plan(z0, goal, steps=2, samples=512, iters=6)
    assert plan.shape == (2, 2)
    assert np.allclose(plan.sum(0), [0.08, -0.04], atol=0.02)
    mlp, m2 = fit_world_model(st, field="cls", kind="mlp", epochs=30)
    assert m2["val_mse_vs_copy"] < 1.0


def test_pca_compressed_store_round_trip(tmp_path, shapes_stores):
    tr, va = shapes_stores
    ctr = compress_store(tr, tmp_path / "ctr", {"patch": 8})
    cva = compress_store(va, tmp_path / "cva", like=ctr)
    assert ctr.fields["patch"]["shape"] == [16, 8] and cva.fields["patch"]["shape"] == [16, 8]
    assert 0 < ctr.meta["pca"]["patch"]["explained"] <= 1
    assert ctr.views == tr.views and np.array_equal(ctr.targets(), tr.targets())
    assert ctr.meta["key"] != tr.meta["key"]
    res = fmht.train(ctr, cva, head="ep", epochs=5, progress=False, out_dir=tmp_path / "run")
    assert res.run_dir is not None and (res.run_dir / "pca.safetensors").exists()
    p = Predictor.load(res.run_dir, device="cpu")
    src = fmht.open_source("synthetic:shapes", split="val", n=128)
    f = p.features([src[0].image])
    assert f["patch"].shape == (1, 16, 8)
    assert torch.allclose(f["patch"][0], cva.load("patch")[0], atol=2e-2)
    assert len(p.predict([src[0].image])["label"]) == 1


def test_depth_task_dense_regression(tmp_path):
    rng = np.random.default_rng(0)
    imgs, maps = [], []
    for _ in range(64):
        # brightness encodes depth: a bright square is near (depth 1), the rest far (depth 4)
        im = np.full((64, 64, 3), 30, np.uint8)
        d = np.full((16, 16), 4.0, np.float32)
        x, y = rng.integers(0, 32, 2)
        im[y : y + 32, x : x + 32] = 230
        d[y // 4 : y // 4 + 8, x // 4 : x // 4 + 8] = 1.0
        d[0, 0] = np.nan  # invalid pixels are ignored
        imgs.append(Image.fromarray(im))
        maps.append(d)
    src = ArraySource(imgs, np.stack(maps), {"task": "depth"}, name="depth")
    st = fmht.extract("toy-vit", src, tmp_path / "s", pool=["patch"], **KW)
    assert st.task_hint == "depth"
    res = fmht.train(st, head="dense", epochs=25, lr=1e-2, progress=False, out_dir=tmp_path / "run")
    assert res.task.name == "depth"
    assert res.metrics["val_abs_rel"] < 0.35 and res.metrics["val_delta1"] > 0.6
    out = Predictor.load(tmp_path / "run", device="cpu").predict([imgs[0]])
    assert out["depth"].shape[0] == 1 and torch.all(out["depth"] > 0)


def test_depth_folder_source(tmp_path):
    (tmp_path / "d" / "images").mkdir(parents=True)
    (tmp_path / "d" / "depth").mkdir()
    Image.fromarray(np.zeros((40, 60, 3), np.uint8)).save(tmp_path / "d" / "images" / "a.png")
    np.save(tmp_path / "d" / "depth" / "a.npy", np.arange(40 * 60, dtype=np.float32).reshape(40, 60))
    Image.fromarray(np.full((40, 60), 1500, np.uint16)).save(tmp_path / "d" / "depth" / "b.png")
    Image.fromarray(np.zeros((40, 60, 3), np.uint8)).save(tmp_path / "d" / "images" / "b.png")
    src = fmht.open_source(f"depth:{tmp_path / 'd'}", map_size=8, depth_scale=1e-3)
    assert len(src) == 2 and src.meta["task"] == "depth"
    assert src[0].target.shape == (8, 8)
    assert np.allclose(src[1].target, 1.5)


def test_full_onnx_export_matches_torch(tmp_path, shapes_stores):
    ort = pytest.importorskip("onnxruntime")
    tr, va = shapes_stores
    res = fmht.train(tr, va, head="ep", epochs=2, progress=False, out_dir=tmp_path / "run")
    p = Predictor.load(res.run_dir, device="cpu")
    path = p.export_onnx(tmp_path / "full.onnx", full=True)
    assert (tmp_path / "full.onnx.json").exists()
    src = fmht.open_source("synthetic:shapes", split="val", n=128)
    ims = [src[i].image for i in range(3)]
    px = p.backbones[0].preprocess(ims).numpy()
    out = ort.InferenceSession(str(path)).run(None, {"pixels": px})[0]
    ref = p.predict(ims)["probs"].numpy()
    assert np.allclose(torch.softmax(torch.from_numpy(out), -1).numpy(), ref, atol=1e-4)


def test_cli_compress_world_export(tmp_path, shapes_stores):
    runner = CliRunner()
    tr, _ = shapes_stores
    r = runner.invoke(app, ["store", "compress", str(tr.path), str(tmp_path / "c"), "--field", "patch=4"])
    assert r.exit_code == 0, r.output
    assert "variance kept" in r.output
    st, _ = _linear_episode_store(tmp_path / "eps")
    r = runner.invoke(app, ["world", str(st.path), "--out", str(tmp_path / "wm")])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "wm" / "world.json").exists()
    r = runner.invoke(app, ["demo-data", "reach", str(tmp_path / "lang"), "--episodes", "2", "--steps", "3",
                            "--goals", "2"])
    assert r.exit_code == 0, r.output
    assert "task" in np.load(sorted((tmp_path / "lang").glob("*.npz"))[0]).files


def test_instruction_conditioning_needs_interaction(tmp_path):
    # y = x[instruction]: no additive model of [x, onehot] can solve it
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=(n, 2)).astype(np.float32)
    ti = rng.integers(0, 2, n)
    y = x[np.arange(n), ti][:, None].astype(np.float32)
    st = FeatureStore.create(
        tmp_path / "s", n=n, views=1, fields={"cls": ((2,), "float32")},
        meta={"backbone": {"name": "synthetic"}, "dataset": {"meta": {"task": "regression", "tasks": ["first", "second"]}}},
        targets=((1,), "float32"), extras={"task_index": ((), "int64")},
    )
    st.write(0, 0, {"cls": torch.tensor(x)}, y, {"task_index": ti})
    st.flush(n, complete=True)
    inputs = ["cls", "task_onehot"]
    crossed = fmht.train(st, head="ridge", inputs=inputs, task="regression", progress=False)
    plain = fmht.train(st, head="ridge", inputs=inputs, task="regression", head_kwargs={"interact": False}, progress=False)
    film = fmht.train(st, head="mlp", inputs=inputs, task="regression", epochs=60, lr=3e-3, progress=False)
    assert crossed.metrics["val_r2"] > 0.99 and plain.metrics["val_r2"] < 0.6
    assert film.metrics["val_r2"] > 0.9


def test_spatial_softmax_keypoint_heads(tmp_path):
    from fmht.heads.sgd import SpatialSoftmax

    # a peaked token map -> keypoint at that location
    ss = SpatialSoftmax(4, 1)
    tok = torch.zeros(1, 16, 4)
    tok[:, :, 1] = 1.0
    tok[0, 3 * 4 + 0] = torch.tensor([5.0, 0.0, 0.0, 0.0])  # row 3, col 0 -> (x=-1, y=+1)
    with torch.no_grad():
        ss.proj.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        ss.proj.bias.zero_()
        ss.log_temp.fill_(math.log(0.05))
        kp = ss(tok)
    assert kp.shape == (1, 2) and kp[0, 0] < -0.9 and kp[0, 1] > 0.9

    rng = np.random.default_rng(0)
    imgs, ys = [], []
    for _ in range(160):
        im = np.zeros((64, 64, 3), np.uint8)
        x, y = rng.integers(0, 48, 2)
        im[y : y + 16, x : x + 16] = 255
        imgs.append(Image.fromarray(im))
        ys.append([x / 48, y / 48])
    src = ArraySource(imgs, np.array(ys, np.float32), {"task": "regression"}, name="pos")
    st = fmht.extract("toy-vit", src, tmp_path / "s", pool=["patch"], **KW)
    for head in ("mlp", "flow"):
        res = fmht.train(st, head=head, inputs=["patch"], head_kwargs={"keypoints": 8}, epochs=30, lr=3e-3,
                         progress=False, out_dir=tmp_path / head)
        assert np.isfinite(res.metrics["val_mae"])
        assert Predictor.load(tmp_path / head, device="cpu").head.kp.k == 8
    assert res.metrics["val_mae"] < 0.2


def test_merge_episode_stores_keeps_episodes_and_tasks_apart(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    make_reach_episodes(a, n_episodes=4, steps=5, goals=2, seed=0)
    make_reach_episodes(b, n_episodes=4, steps=5, goals=2, seed=1)
    sa = fmht.extract("toy-vit", f"episodes:{a}", tmp_path / "sa", **KW)
    sb = fmht.extract("toy-vit", f"episodes:{b}", tmp_path / "sb", **KW)
    m = fmht.store.merge_stores([sa.path, sb.path], tmp_path / "m")
    ep = np.asarray(m.extra("episode_index"))
    assert len(np.unique(ep)) == len(np.unique(sa.extra("episode_index"))) + len(np.unique(sb.extra("episode_index")))
    tasks = m.meta["dataset"]["meta"]["tasks"]
    for st, off in ((sa, 0), (sb, sa.n)):
        own = st.meta["dataset"]["meta"]["tasks"]
        ti = np.asarray(st.extra("task_index"))
        got = np.asarray(m.extra("task_index"))[off : off + st.n]
        assert [tasks[i] for i in got] == [own[i] for i in ti]


def test_episode_action_chunks_override_targets(tmp_path):
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 255, (5, 16, 16, 3), dtype=np.uint8)
    chunks = rng.normal(size=(5, 4, 2)).astype(np.float32)
    np.savez(tmp_path / "episode_0.npz", images=imgs, actions=chunks[:, 0], action_chunks=chunks,
             state=np.zeros((5, 1), np.float32))
    src = EpisodeSource(tmp_path, chunk=3)
    s = src[4]
    assert np.allclose(s.target, chunks[4, :3])
    assert s.extras["action_pad"].sum() == 0
