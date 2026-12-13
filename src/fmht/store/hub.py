"""Share feature stores and trained heads through the Hugging Face Hub.

Extracting features is the only expensive step; once one person has paid for it,
everybody else can ``fmht store pull`` and train heads in minutes.
"""

from __future__ import annotations

from pathlib import Path

from ..utils import cache_root, read_json

CARD = """---
tags: [fmht, frozen-features, {family}]
---
# Cached features: {backbone} on {dataset}

Created with [foundation-model-head-training](https://github.com/rsasaki0109/foundation-model-head-training).

| | |
|---|---|
| backbone | `{model_id}` |
| samples | {n} x {views} view(s) |
| fields | {fields} |
| image size | {image_size} |

```bash
pip install foundation-model-head-training
fmht store pull {repo_id}
fmht train --train <local path printed above> --head linear
```
"""


def push_store(path: str | Path, repo_id: str, private: bool = True, path_in_repo: str | None = None) -> str:
    from huggingface_hub import HfApi

    path = Path(path)
    meta = read_json(path / "meta.json")
    if not meta.get("complete"):
        raise RuntimeError("refusing to push an incomplete store; finish extraction first")
    bb = meta.get("backbone", {})
    card = CARD.format(
        family=bb.get("family") or "vision",
        backbone=bb.get("name"),
        dataset=meta.get("dataset", {}).get("fingerprint", {}).get("type", "dataset"),
        model_id=bb.get("model_id"),
        n=meta["n"],
        views=meta["views"],
        fields=", ".join(f"`{k}` {tuple(v['shape'])} {v['dtype']}" for k, v in meta["fields"].items()),
        image_size=bb.get("image_size"),
        repo_id=repo_id,
    )
    readme = path / "README.md"
    if not readme.exists():
        readme.write_text(card)
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(path), repo_id=repo_id, repo_type="dataset", path_in_repo=path_in_repo)
    return f"https://huggingface.co/datasets/{repo_id}"


def pull_store(
    repo_id: str,
    local_dir: str | Path | None = None,
    revision: str | None = None,
    subfolder: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    local = Path(local_dir) if local_dir else cache_root() / "hub" / repo_id.replace("/", "__")
    snapshot_download(repo_id, repo_type="dataset", local_dir=str(local), revision=revision)
    return local / subfolder if subfolder else local
