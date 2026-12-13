"""LeRobot adapter tests on tiny synthetic datasets written in the v3.0 / v2.1 layouts."""

import io
import json

import numpy as np
import pytest

import fmht

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
av = pytest.importorskip("av")

FPS = 10
EP_LENS = [7, 5, 9]
CAM = "observation.images.top"


def _frame(ep: int, t: int) -> np.ndarray:
    """A frame whose content encodes (episode, frame) as a brightness level -> easy to verify."""
    img = np.zeros((48, 64, 3), np.uint8)
    img[:, :, 0] = 20 * ep + 10
    img[:, :, 1] = 25 * t
    return img


def _write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        cc = getattr(s, "codec_context", s)
        cc.width, cc.height, cc.pix_fmt, cc.bit_rate = 64, 48, "yuv420p", 4_000_000
        for f in frames:
            for pkt in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _rows():
    rows, g = [], 0
    for ep, n in enumerate(EP_LENS):
        for t in range(n):
            rows.append(
                {
                    "observation.state": [float(ep), float(t)],
                    "action": [float(ep * 100 + t), -float(t)],
                    "episode_index": ep,
                    "frame_index": t,
                    "timestamp": t / FPS,
                    "next.reward": float(t == n - 1),
                    "index": g,
                    "task_index": ep % 2,
                }
            )
            g += 1
    return rows


def _info(version, image_dtype, data_path, video_path):
    return {
        "codebase_version": version,
        "fps": FPS,
        "chunks_size": 1000,
        "total_frames": sum(EP_LENS),
        "total_episodes": len(EP_LENS),
        "data_path": data_path,
        "video_path": video_path,
        "features": {
            CAM: {"dtype": image_dtype, "shape": [48, 64, 3]},
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [2]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "next.reward": {"dtype": "float32", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }


def _table(rows, with_images=False):
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    arrays = {}
    for k, v in cols.items():
        if k in ("observation.state", "action"):
            arrays[k] = pa.array(v, type=pa.list_(pa.float32(), 2))
        elif k in ("timestamp", "next.reward"):
            arrays[k] = pa.array(v, type=pa.float32())
        else:
            arrays[k] = pa.array(v, type=pa.int64())
    if with_images:
        imgs = []
        for r in rows:
            buf = io.BytesIO()
            from PIL import Image

            Image.fromarray(_frame(r["episode_index"], r["frame_index"])).save(buf, format="PNG")
            imgs.append({"bytes": buf.getvalue(), "path": None})
        arrays[CAM] = pa.array(imgs, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
    return pa.table(arrays)


def make_v3(root, image=False):
    rows = _rows()
    (root / "meta").mkdir(parents=True)
    info = _info(
        "v3.0",
        "image" if image else "video",
        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        None if image else "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    )
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "data" / "chunk-000").mkdir(parents=True)
    # two data files to exercise multi-file reading
    pq.write_table(_table(rows[:7], image), root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(_table(rows[7:], image), root / "data" / "chunk-000" / "file-001.parquet")
    pq.write_table(
        pa.table({"task_index": [0, 1], "__index_level_0__": ["pick the cube", "place the cube"]}),
        root / "meta" / "tasks.parquet",
    )
    # all episodes concatenated in ONE video file, as in real v3.0 datasets
    ep_rows, t0 = [], 0.0
    for ep, n in enumerate(EP_LENS):
        ep_rows.append(
            {
                "episode_index": ep,
                "length": n,
                f"videos/{CAM}/chunk_index": 0,
                f"videos/{CAM}/file_index": 0,
                f"videos/{CAM}/from_timestamp": t0,
                f"videos/{CAM}/to_timestamp": t0 + n / FPS,
            }
        )
        t0 += n / FPS
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(ep_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    if not image:
        frames = [_frame(ep, t) for ep, n in enumerate(EP_LENS) for t in range(n)]
        _write_video(root / "videos" / CAM / "chunk-000" / "file-000.mp4", frames)
    return root


def make_v21(root):
    rows = _rows()
    (root / "meta").mkdir(parents=True)
    info = _info(
        "v2.1",
        "video",
        "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": e, "length": n, "tasks": ["t"]}) for e, n in enumerate(EP_LENS)
        )
    )
    (root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "t"}) + "\n" + json.dumps({"task_index": 1, "task": "u"})
    )
    (root / "data" / "chunk-000").mkdir(parents=True)
    for ep, n in enumerate(EP_LENS):
        ep_rows = [r for r in rows if r["episode_index"] == ep]
        pq.write_table(_table(ep_rows), root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        _write_video(
            root / "videos" / "chunk-000" / CAM / f"episode_{ep:06d}.mp4", [_frame(ep, t) for t in range(n)]
        )
    return root


def _check_frames(src):
    for i in range(len(src)):
        s = src[i]
        ep, t = (int(x) for x in s.key[2:].split("/"))
        img = np.asarray(s.image).astype(int)
        ref = _frame(ep, t).astype(int)
        assert np.abs(img - ref).mean() < 6, (s.key, np.abs(img - ref).mean())


@pytest.mark.parametrize("maker", ["v3_video", "v3_image", "v21_video"])
def test_lerobot_formats(tmp_path, maker):
    root = {"v3_video": make_v3, "v3_image": lambda r: make_v3(r, image=True), "v21_video": make_v21}[maker](
        tmp_path / "ds"
    )
    src = fmht.open_source(f"lerobot:{root}", chunk=4, extra_keys=["next.reward"])
    assert len(src) == sum(EP_LENS)
    assert src.meta["task"] == "policy" and src.meta["action_dim"] == 2 and src.meta["camera"] == CAM
    assert src.meta["tasks"][0] in ("pick the cube", "t")
    _check_frames(src)
    s = src[5]  # episode 0, frame 5 of 7 -> 2 real actions + 2 padded
    assert s.key == "ep0/5"
    assert s.extras["action_pad"].tolist() == [0, 0, 1, 1]
    assert s.target[:, 0].tolist() == [5, 6, 6, 6]
    assert s.extras["state"].tolist() == [0, 5]
    assert "next_reward" in s.extras
    assert np.array_equal(src.target_array()[5], s.target)


def test_lerobot_episode_selection_stride_and_training(tmp_path):
    root = make_v3(tmp_path / "ds")
    src = fmht.open_source(f"lerobot:{root}", chunk=3, episodes=[1, 2])
    assert len(src) == EP_LENS[1] + EP_LENS[2]
    assert src[0].key == "ep1/0"
    _check_frames(src)
    strided = fmht.open_source(f"lerobot:{root}", chunk=3, stride=2)
    assert all(int(strided[i].key.split("/")[1]) % 2 == 0 for i in range(len(strided)))

    store = fmht.extract("toy-vit", src, tmp_path / "st", num_workers=0, progress=False)
    assert {"state", "episode_index", "action_pad", "task_index"} <= set(store.extras)
    res = fmht.train(store, head="mlp", epochs=3, history=1, val_fraction=0.5, progress=False)
    assert res.task.name == "policy" and "state" in res.inputs and "task_index" not in res.inputs


def test_lerobot_extraction_with_forked_workers(tmp_path):
    """Regression: video decoded in the parent must not deadlock forked DataLoader workers."""
    import subprocess
    import sys
    import textwrap

    root = make_v3(tmp_path / "ds")
    code = textwrap.dedent(
        f"""
        import fmht
        src = fmht.open_source("lerobot:{root}", chunk=2)
        src[0]  # decode video in the parent before workers are forked
        st = fmht.extract("toy-vit", src, r"{tmp_path / "st"}", num_workers=2, batch_size=4, progress=False)
        assert st.complete and st.n == {sum(EP_LENS)}
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-2000:]
