"""LeRobot dataset adapter (codebase v3.0 and v2.x) -- no dependency on the ``lerobot`` package.

Reads a LeRobot dataset straight from the Hugging Face Hub (or a local copy) with
``pyarrow`` + ``PyAV`` and exposes every frame as a sample for policy learning on frozen
features::

    fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --out feats/pusht
    fmht train --train feats/pusht/train --head ridge

Per sample:

* ``image``  -- the frame of one camera (``camera=``; default: the first visual feature)
* ``target`` -- action chunk ``(chunk, A)``: actions ``t .. t+chunk-1`` of the episode,
  padded with the last action past the episode end
* extras     -- ``state`` (``observation.state``), ``episode_index``, ``frame_index``,
  ``action_pad``, ``task_index`` and any per-frame column listed in ``extra_keys``
  (e.g. ``next.reward``, ``next.success`` for reward / success models)

Several cameras: extract one store per camera (``--camera``) and train on the fused stores
(``--train cam1_store,cam2_store``). Sample keys are camera independent, so fusion works.

Video frames are decoded one episode at a time (a small per-process LRU cache keeps
sequential extraction fast) and optionally downscaled so the shorter side is at most
``max_side`` pixels, which bounds memory for high-resolution cameras (the backbone resizes
to ~224 px anyway).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .sources import Sample, Source

VISUAL_DTYPES = ("video", "image")


def _require(mod: str, extra: str = "lerobot"):
    try:
        return __import__(mod)
    except ImportError as e:  # pragma: no cover
        raise ImportError(f"the LeRobot adapter needs `pip install 'foundation-model-head-training[{extra}]'` ({mod})") from e


def _resolve_root(repo_or_path: str, revision: str | None, cameras: list[str] | None, root: str | Path | None) -> tuple[Path, str]:
    p = Path(repo_or_path)
    if (p / "meta" / "info.json").exists():
        return p, str(p.resolve())
    from huggingface_hub import hf_hub_download, snapshot_download

    info = json.loads(Path(hf_hub_download(repo_or_path, "meta/info.json", repo_type="dataset", revision=revision)).read_text())
    patterns = ["meta/*", "meta/**", "data/**"]
    vkeys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    for k in cameras or vkeys:
        if k in vkeys:
            patterns += [f"videos/{k}/**", f"videos/*/{k}/**"]  # v3.0 and v2.x layouts
    local = snapshot_download(
        repo_or_path,
        repo_type="dataset",
        revision=revision,
        allow_patterns=patterns,
        local_dir=str(Path(root) / repo_or_path.replace("/", "__")) if root else None,
    )
    return Path(local), f"hf://{repo_or_path}@{revision or 'main'}"


class LeRobotSource(Source):
    def __init__(
        self,
        repo_or_path: str,
        camera: str | None = None,
        chunk: int = 8,
        episodes: list[int] | None = None,
        stride: int = 1,
        state_key: str = "observation.state",
        action_key: str = "action",
        extra_keys: tuple[str, ...] | list[str] = (),
        revision: str | None = None,
        root: str | Path | None = None,
        max_side: int | None = 256,
        cache_episodes: int = 2,
    ):
        _require("pyarrow")
        self.root, self.origin = _resolve_root(repo_or_path, revision, [camera] if camera else None, root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.version = str(self.info.get("codebase_version", "v2.1"))
        self.fps = float(self.info.get("fps", 30))
        feats = self.info["features"]
        visual = [k for k, v in feats.items() if v["dtype"] in VISUAL_DTYPES]
        if not visual:
            raise ValueError(f"{repo_or_path} has no image/video features")
        self.camera = camera or visual[0]
        if self.camera not in visual:
            raise KeyError(f"camera {self.camera!r} not in {visual}")
        self.camera_dtype = feats[self.camera]["dtype"]
        if action_key not in feats:
            raise KeyError(f"action key {action_key!r} not in features {list(feats)}")
        self.state_key = state_key if state_key in feats else None
        self.action_key, self.chunk, self.stride, self.max_side = action_key, chunk, stride, max_side
        self.extra_keys = [k for k in extra_keys if k in feats]
        self._episodes_meta = self._read_episodes()
        self._load_frames(episodes)
        self._cache: OrderedDict[int, list[np.ndarray]] = OrderedDict()
        self._cache_size = cache_episodes
        self.tasks = self._read_tasks()
        self.meta = {
            "task": "policy",
            "action_dim": int(self.actions.shape[-1]),
            "state_dim": None if self.states is None else int(self.states.shape[-1]),
            "chunk": chunk,
            "episodes": int(len(np.unique(self.ep))),
            "fps": self.fps,
            "camera": self.camera,
            "cameras": visual,
            "lerobot_version": self.version,
            "tasks": self.tasks,
            "origin": self.origin,
        }

    # ------------------------------------------------------------------ metadata
    def _read_episodes(self) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        if self.version.startswith("v3"):
            import pyarrow.parquet as pq

            for f in sorted((self.root / "meta" / "episodes").rglob("*.parquet")):
                cols = [c for c in pq.read_schema(f).names if not c.startswith("stats/")]
                for row in pq.read_table(f, columns=cols).to_pylist():
                    out[int(row["episode_index"])] = row
        else:
            p = self.root / "meta" / "episodes.jsonl"
            if p.exists():
                for ln in p.read_text().splitlines():
                    if ln.strip():
                        row = json.loads(ln)
                        out[int(row["episode_index"])] = row
        return out

    def _read_tasks(self) -> list[str]:
        p3, p2 = self.root / "meta" / "tasks.parquet", self.root / "meta" / "tasks.jsonl"
        if p3.exists():
            import pyarrow.parquet as pq

            rows = pq.read_table(p3).to_pylist()  # task string is a column or the pandas index
            rows.sort(key=lambda r: r["task_index"])
            return [str(r.get("task", r.get("__index_level_0__", r["task_index"]))) for r in rows]
        if p2.exists():
            rows = [json.loads(ln) for ln in p2.read_text().splitlines() if ln.strip()]
            rows.sort(key=lambda r: r["task_index"])
            return [r["task"] for r in rows]
        return []

    def _data_files(self) -> list[Path]:
        return sorted((self.root / "data").rglob("*.parquet"))

    def _load_frames(self, episodes: list[int] | None) -> None:
        import pyarrow.parquet as pq

        want = [self.action_key, "episode_index", "frame_index", "timestamp"]
        want += [k for k in (self.state_key, "task_index") if k]
        want += self.extra_keys
        cols: dict[str, list[np.ndarray]] = {k: [] for k in want}
        images: list[Any] = []
        sel = None if episodes is None else set(int(e) for e in episodes)
        for f in self._data_files():
            names = pq.read_schema(f).names
            read = [c for c in want if c in names] + ([self.camera] if self.camera_dtype == "image" else [])
            t = pq.read_table(f, columns=read)
            ep = t.column("episode_index").to_numpy()
            mask = np.ones(len(ep), bool) if sel is None else np.isin(ep, list(sel))
            if not mask.any():
                continue
            idx = np.where(mask)[0]
            for c in want:
                if c in names:
                    cols[c].append(_to_numpy(t.column(c)).take(idx, axis=0))
            if self.camera_dtype == "image":
                col = t.column(self.camera)
                images.extend(col.take(idx).to_pylist())
        if not cols["episode_index"]:
            raise ValueError("no frames selected (check `episodes`)")
        cat = {k: np.concatenate(v) for k, v in cols.items() if v}
        order = np.lexsort((cat["frame_index"], cat["episode_index"]))
        self.ep = cat["episode_index"][order].astype(np.int64)
        self.frame = cat["frame_index"][order].astype(np.int64)
        self.timestamp = cat["timestamp"][order].astype(np.float64)
        self.actions = cat[self.action_key][order].astype(np.float32).reshape(len(order), -1)
        self.states = cat[self.state_key][order].astype(np.float32).reshape(len(order), -1) if self.state_key in cat else None
        self.task_index = cat["task_index"][order].astype(np.int64) if "task_index" in cat else np.zeros(len(order), np.int64)
        self.extra_cols = {k: cat[k][order].astype(np.float32).reshape(len(order), -1) for k in self.extra_keys if k in cat}
        self.images = [images[i] for i in order] if images else None
        # episode boundaries (rows are sorted by episode, frame)
        starts = np.r_[0, np.where(np.diff(self.ep) != 0)[0] + 1]
        ends = np.r_[starts[1:], len(self.ep)]
        self.ep_end = np.empty(len(self.ep), np.int64)
        self.ep_start = np.empty(len(self.ep), np.int64)
        for s, e in zip(starts, ends):
            self.ep_end[s:e], self.ep_start[s:e] = e, s
        self.rows = np.where((self.frame % self.stride) == 0)[0] if self.stride > 1 else np.arange(len(self.ep))

    # ------------------------------------------------------------------ video
    def _video_path_and_window(self, ep: int) -> tuple[Path, float, float | None]:
        tmpl = self.info.get("video_path")
        meta = self._episodes_meta.get(ep, {})
        if self.version.startswith("v3"):
            k = self.camera
            chunk, fidx = meta[f"videos/{k}/chunk_index"], meta[f"videos/{k}/file_index"]
            rel = tmpl.format(video_key=k, chunk_index=chunk, file_index=fidx)
            return self.root / rel, float(meta[f"videos/{k}/from_timestamp"]), float(meta[f"videos/{k}/to_timestamp"])
        chunks_size = int(self.info.get("chunks_size", 1000))
        rel = tmpl.format(episode_chunk=ep // chunks_size, video_key=self.camera, episode_index=ep)
        return self.root / rel, 0.0, None

    def _decode_episode(self, ep: int, n_frames: int) -> list[np.ndarray]:
        av = _require("av")
        path, t0, t1 = self._video_path_and_window(ep)
        frames: list[np.ndarray | None] = [None] * n_frames
        half = 0.5 / self.fps
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            if t0 > 0:
                container.seek(int(max(0.0, t0 - 1.0) / stream.time_base), stream=stream, backward=True, any_frame=False)
            for fr in container.decode(stream):
                if fr.pts is None:
                    continue
                t = float(fr.pts * stream.time_base)
                if t < t0 - half:
                    continue
                if t1 is not None and t > t1 + half:
                    break
                i = int(round((t - t0) * self.fps))
                if i >= n_frames:
                    if t1 is None:
                        break
                    continue
                if 0 <= i and frames[i] is None:
                    frames[i] = self._shrink(_rgb(fr))
        last = None  # fill frames that failed to decode with the nearest previous/next frame
        for i in range(n_frames):
            if frames[i] is None:
                frames[i] = last
            last = frames[i]
        nxt = next((f for f in frames if f is not None), None)
        if nxt is None:
            raise RuntimeError(f"could not decode any frame of episode {ep} from {path}")
        return [f if f is not None else nxt for f in frames]

    def _shrink(self, arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape[:2]
        if self.max_side is None or min(h, w) <= self.max_side:
            return arr
        s = self.max_side / min(h, w)
        return np.asarray(Image.fromarray(arr).resize((round(w * s), round(h * s)), Image.BILINEAR))

    def _frame_image(self, row: int) -> Image.Image:
        if self.images is not None:
            item = self.images[row]
            data = item["bytes"] if isinstance(item, dict) else item
            if data is None and isinstance(item, dict) and item.get("path"):
                return Image.open(self.root / item["path"]).convert("RGB")
            return Image.fromarray(self._shrink(np.asarray(Image.open(BytesIO(data)).convert("RGB"))))
        ep = int(self.ep[row])
        if ep not in self._cache:
            n = int(self.ep_end[row] - self.ep_start[row])
            n = max(n, int(self.frame[self.ep_end[row] - 1]) + 1)
            self._cache[ep] = self._decode_episode(ep, n)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        self._cache.move_to_end(ep)
        return Image.fromarray(self._cache[ep][int(self.frame[row])])

    # ------------------------------------------------------------------ Source API
    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Sample:
        r = int(self.rows[i])
        end = int(self.ep_end[r])
        idx = np.arange(r, r + self.chunk)
        pad = (idx >= end).astype(np.float32)
        target = self.actions[np.minimum(idx, end - 1)]
        extras: dict[str, np.ndarray] = {
            "episode_index": np.array(self.ep[r], np.int64),
            "frame_index": np.array(self.frame[r], np.int64),
            "action_pad": pad,
            "task_index": np.array(self.task_index[r], np.int64),
        }
        if self.states is not None:
            extras["state"] = self.states[r]
        for k, v in self.extra_cols.items():
            extras[k.replace(".", "_")] = v[r]
        return Sample(f"ep{int(self.ep[r])}/{int(self.frame[r])}", self._frame_image(r), target, extras)

    def target_array(self) -> np.ndarray:
        end = self.ep_end[self.rows]
        idx = np.minimum(self.rows[:, None] + np.arange(self.chunk)[None], end[:, None] - 1)
        return self.actions[idx]

    def fingerprint(self) -> dict[str, Any]:
        return {
            "type": "lerobot",
            "origin": self.origin,
            "version": self.version,
            "total_frames": self.info.get("total_frames"),
            "camera": self.camera,
            "chunk": self.chunk,
            "stride": self.stride,
            "episodes": np.unique(self.ep).tolist(),
            "action_key": self.action_key,
            "state_key": self.state_key,
            "extra_keys": self.extra_keys,
            "max_side": self.max_side,
        }


def _rgb(frame: Any) -> np.ndarray:
    """Decode to RGB with a single-threaded swscale context.

    A multi-threaded swscale context created in the parent process makes forked DataLoader
    workers deadlock on their first conversion, so threading is disabled explicitly.
    """
    try:
        return frame.to_ndarray(format="rgb24", threads=1)
    except TypeError:  # PyAV versions without the `threads` argument
        return frame.to_ndarray(format="rgb24")


def _to_numpy(col: Any) -> np.ndarray:
    """pyarrow column (scalars or fixed-size lists) -> numpy array."""
    import pyarrow as pa

    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_fixed_size_list(col.type):
        flat = col.flatten().to_numpy(zero_copy_only=False)
        return flat.reshape(len(col), col.type.list_size)
    if pa.types.is_list(col.type):
        return np.asarray(col.to_pylist(), dtype=np.float32)
    return col.to_numpy(zero_copy_only=False)
