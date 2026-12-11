#!/usr/bin/env python3
"""Download the released checkpoints from the Hugging Face Hub and verify SHA256.

    python scripts/download_checkpoints.py                 # everything (~2.7 GB)
    python scripts/download_checkpoints.py fig3c fig3d_ds2  # selected groups
    python scripts/download_checkpoints.py --list           # show groups and sizes

Files land in data/checkpoints/<group folder>/, the layout every evaluation
script expects. Fig. 3(a)/(b) checkpoints are small and already ship with the
repository; downloading them again only re-verifies them.
Set HF_TOKEN if the repository requires authentication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO_ID = "msabih/rethinking-neural-nonlinearity-as-gating"
ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "checkpoints"
GROUPS = {
    "fig3a": "fig3a_resmlp_cifar10",
    "fig3b": "fig3b_resnet_cifar10",
    "fig3c": "fig3c_ds2_an4",
    "fig3d_ds2": "fig3d_ds2_an4",
    "fig3d_mamba": "fig3d_mamba_hippocampus",
}


def _request(url: str) -> urllib.request.Request:
    req = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def list_files() -> list[dict]:
    url = f"https://huggingface.co/api/models/{REPO_ID}/tree/main?recursive=true"
    with urllib.request.urlopen(_request(url)) as r:
        tree = json.load(r)
    return [f for f in tree if f["type"] == "file" and "/" in f["path"]]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(entry: dict) -> str:
    path, want = entry["path"], entry["lfs"]["oid"]
    out = DEST / path
    if out.exists() and sha256(out) == want:
        return "ok (cached)"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    url = f"https://huggingface.co/{REPO_ID}/resolve/main/{path}"
    with urllib.request.urlopen(_request(url)) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if sha256(tmp) != want:
        tmp.unlink()
        raise RuntimeError(f"SHA256 mismatch for {path}")
    tmp.replace(out)
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="*", choices=list(GROUPS), help="groups to fetch (default: all)")
    ap.add_argument("--list", action="store_true", help="list groups and sizes, download nothing")
    args = ap.parse_args()

    files = list_files()
    wanted = {GROUPS[g] for g in (args.groups or GROUPS)}
    if args.list:
        for g, folder in GROUPS.items():
            sel = [f for f in files if f["path"].split("/")[0] == folder]
            size = sum(f["lfs"]["size"] for f in sel) / 1e6
            print(f"{g:12s} {folder:26s} {len(sel):3d} files {size:8.1f} MB")
        return 0
    sel = [f for f in files if f["path"].split("/")[0] in wanted]
    for i, f in enumerate(sel, 1):
        print(f"[{i:2d}/{len(sel)}] {f['path']:70s} {fetch(f)}", flush=True)
    print(f"done: {len(sel)} files under {DEST.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
