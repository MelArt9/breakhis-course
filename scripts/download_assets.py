"""Download exact Release assets; no third-party packages required (Python >=3.11)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, expected_sha256, expected_bytes=None):
    """Validate complete bytes before an atomic replace, preserving existing files on failure."""
    if path.is_file() and sha(path) == expected_sha256:
        print(f"Verified existing: {path.relative_to(ROOT)}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            request = urllib.request.Request(url, headers={"User-Agent": "breakhis-course-assets/1"})
            digest = hashlib.sha256()
            total = 0
            print(f"Downloading: {url}", flush=True)
            with urllib.request.urlopen(request, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        if expected_bytes is not None and total != expected_bytes:
            raise ValueError(f"Size mismatch for {path.name}: {total} != {expected_bytes}")
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {path.name}; original file preserved")
        os.replace(temporary, path)
        print(f"Verified SHA-256: {path.relative_to(ROOT)}", flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true", help="Download original 400x ZIP for EDA and Run All")
    parser.add_argument("--models", action="store_true", help="Download the three selected trained checkpoints")
    parser.add_argument("--training", action="store_true", help="Download two original ImageNet initializations for optional NEW CUDA training")
    args = parser.parse_args()
    if not (args.data or args.models or args.training):
        parser.error("Choose --data, --models and/or --training")
    manifest = json.loads((ROOT / "release_assets.json").read_text(encoding="utf8"))
    base = f'https://github.com/{manifest["repository"]}/releases/download/{manifest["tag"]}'
    for asset in manifest["assets"]:
        if (asset["kind"] == "data" and args.data) or (asset["kind"] == "model" and args.models):
            download(f'{base}/{asset["name"]}', ROOT / asset["path"], asset["sha256"], asset["bytes"])
    if args.training:
        provenance = json.loads((ROOT / "artifacts/partial_image_selection/provenance.json").read_text(encoding="utf8"))
        for name, digest in provenance["pretrained_sha256"].items():
            download(f"https://download.pytorch.org/models/{name}", ROOT / "artifacts/partial_image_selection/pretrained" / name, digest)


if __name__ == "__main__":
    main()
