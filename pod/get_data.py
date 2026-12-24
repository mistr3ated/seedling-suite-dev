# Seedling suite (development) — download the token stream from Hugging Face and check it
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     python pod/get_data.py <data dir>
#
# Downloads psychometrics-ai/seedling-pretraining-tokens one part at a time, checks each file against SHA256SUMS,
# appends the four parts to train.bin (deleting each part after it is appended, so the disk needs ~100 GB, not 160)
# and checks train.bin's fingerprint. Does nothing if train.bin already has the right fingerprint.

import hashlib
import os
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "psychometrics-ai/seedling-pretraining-tokens"
FINGERPRINT = "80002429560:f1c524cd81419e70f80c9fab8b74684c"
PARTS = [f"train.bin.part{i}" for i in range(4)]
OTHER = ["val.bin", "val_fineweb.bin", "val_edu.bin", "tokenizer/vocab.json", "tokenizer/merges.txt", "manifest.json"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint(path, chunk=1 << 24):
    h = hashlib.md5()
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        f.seek(max(0, size - chunk))
        h.update(f.read(chunk))
    return f"{size}:{h.hexdigest()}"


def download(name, data, tries=10):
    """hf_hub_download with retries: rate limits (429) and dropped connections wait and try again."""
    for i in range(tries):
        try:
            return Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=data))
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"{name}: download failed ({e!r}), retrying in {60 * (i + 1)} s", flush=True)
            time.sleep(60 * (i + 1))


def get(name, data, sums):
    path = download(name, data)
    if sha256(path) != sums[name]:
        path.unlink()
        raise SystemExit(f"{name}: SHA-256 does not match SHA256SUMS")
    print(f"{name}: checked", flush=True)
    return path


def main(data):
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)
    sums_path = download("SHA256SUMS", data)
    sums = {n: h for h, n in (line.split() for line in sums_path.read_text().splitlines() if line.strip())}
    for name in OTHER:
        if not (data / name).exists() or sha256(data / name) != sums[name]:
            get(name, data, sums)
    train = data / "train.bin"
    if train.exists() and fingerprint(train) == FINGERPRINT:
        print("train.bin: already in place", flush=True)
        return
    train.unlink(missing_ok=True)
    with open(train, "wb") as out:
        for name in PARTS:
            part = get(name, data, sums)
            with open(part, "rb") as f:
                for b in iter(lambda: f.read(1 << 26), b""):
                    out.write(b)
            part.unlink()
    if fingerprint(train) != FINGERPRINT:
        raise SystemExit(f"train.bin fingerprint {fingerprint(train)} != {FINGERPRINT}")
    print(f"train.bin: {FINGERPRINT} (matches the original runs)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
