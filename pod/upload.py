# Seedling suite (development) — upload kept copies to Hugging Face while a run trains
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     python pod/upload.py watch  <run folder> <out dir> <protocol>     # loop until <out dir>/TRAINING_DONE exists
#     python pod/upload.py finish <run folder> <out dir> <protocol>     # final weights, best, latest.pt, run files
#
# Each kept copy is converted (pod/convert.py), checked against the original, uploaded to the public model repo
# psychometrics-ai/<protocol> as a branch named by its token count (0, step1 ... step128, 10M, 20M ... 20B), and
# compared with the uploaded file by SHA-256. Only then is the local copy deleted. If an upload fails, the copy
# stays on disk and is tried again on the next pass. Each upload leaves a record in <out dir>/verification/<branch>.json
# (SHA-256 of the original file, logit difference, hashes of the uploaded files), as for the original runs.
# latest.pt, the run files and the records go to psychometrics-ai/<protocol>-training.

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert   # noqa: E402

ORG = os.environ.get("HF_ORG", "psychometrics-ai")
PRIVATE = os.environ.get("HF_PRIVATE") == "1"          # dry runs only
EARLY_STEPS = (1, 2, 4, 8, 16, 32, 64, 128)
CARD = """---
license: mit
library_name: transformers
pipeline_tag: text-generation
language: en
---

# {name}

Part of the Seedling suite. Training in progress; the model card will be added when training finishes.
"""
api = HfApi()


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def label(step, tokens):
    if step == 0:
        return "0"
    if step in EARLY_STEPS:
        return f"step{step}"
    m = round(tokens / 1e6)
    return f"{m}M" if m < 1000 else f"{m / 1000:g}B"


def ensure_repo(repo):
    api.create_repo(repo, private=PRIVATE, exist_ok=True)
    files = api.list_repo_files(repo)
    if "README.md" not in files:
        api.upload_file(path_or_fileobj=CARD.format(name=repo.split("/")[1]).encode(), path_in_repo="README.md",
                        repo_id=repo, commit_message="Add placeholder card")


def remote_sha(repo, revision, path):
    for f in api.list_repo_tree(repo, revision=revision, expand=True):
        if f.path == path:
            return f.lfs.sha256 if getattr(f, "lfs", None) else None
    return None


def upload_checkpoint(folder, ckpt, repo, revisions, out):
    """Convert, check and upload one checkpoint to each revision, then write its verification record."""
    import torch
    import transformers
    source = sha256(ckpt)
    with tempfile.TemporaryDirectory() as tmp:
        model, tok, ck = convert.convert(folder, ckpt, tmp)
        tokens = ck.get("tokens", ck["step"] * json.load(open(Path(out) / "run.json"))["tokens_per_step"])  # best.pt has no count
        diff = convert.check(model, tok, tmp)
        local = sha256(Path(tmp) / "model.safetensors")
        for rev in revisions:
            if rev != "main":
                api.create_branch(repo, branch=rev, exist_ok=True)
            if remote_sha(repo, rev, "model.safetensors") != local:
                api.upload_folder(folder_path=tmp, repo_id=repo, revision=rev,
                                  commit_message=f"Step {ck['step']:,} ({tokens / 1e6:,.0f}M tokens)")
            if remote_sha(repo, rev, "model.safetensors") != local:
                raise RuntimeError(f"{repo}@{rev}: uploaded file does not match")
        record = dict(max_abs=diff, step=ck["step"], tokens=tokens, revisions=revisions, source=source,
                      commit=os.environ.get("SUITE_COMMIT", ""), transformers=transformers.__version__,
                      torch=torch.__version__, hashes={f.name: sha256(f) for f in sorted(Path(tmp).iterdir())})
        (Path(out) / "verification").mkdir(exist_ok=True)
        json.dump(record, open(Path(out) / "verification" / f"{revisions[0]}.json", "w"), indent=2)
        log(f"uploaded step {ck['step']} to {', '.join(revisions)} (logit difference {diff:.1e})")
        return ck["step"]


def final_step(out):
    return json.load(open(Path(out) / "run.json"))["max_steps"]


def pending(out, settle=60):
    """Kept copies that have not changed for `settle` seconds (finished writing), oldest first."""
    now = time.time()
    return sorted(p for p in (Path(out) / "kept").glob("step_*.pt") if now - p.stat().st_mtime > settle)


def watch(folder, out, protocol):
    repo = f"{ORG}/{protocol}"
    ensure_repo(repo)
    while True:
        done = (Path(out) / "TRAINING_DONE").exists()
        for ckpt in pending(out, settle=0 if done else 60):
            step = int(ckpt.name.split("_")[1])
            tokens = step * json.load(open(Path(out) / "run.json"))["tokens_per_step"]
            revs = [label(step, tokens)] + (["main"] if step == final_step(out) else [])
            try:
                upload_checkpoint(folder, ckpt, repo, revs, out)
                ckpt.unlink()
            except Exception as e:                       # keep the file, try again next pass
                log(f"upload of {ckpt.name} failed, will retry: {e!r}")
        if done and not list((Path(out) / "kept").glob("step_*.pt")):
            return
        time.sleep(120)


def finish(folder, out, protocol):
    out = Path(out)
    repo, training = f"{ORG}/{protocol}", f"{ORG}/{protocol}-training"
    best = out / "best.pt"
    if best.exists():
        import torch
        step = torch.load(best, map_location="cpu", weights_only=False)["step"]
        if step != final_step(out):                      # best differs from the final weights: its own branch
            upload_checkpoint(folder, best, repo, ["best"], out)
    api.create_repo(training, private=PRIVATE, exist_ok=True)
    if "README.md" not in api.list_repo_files(training):
        api.upload_file(path_or_fileobj=CARD.format(name=protocol + "-training").encode(), path_in_repo="README.md",
                        repo_id=training, commit_message="Add placeholder card")
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        for name in ("run.json", "metrics.jsonl", "evals.jsonl"):
            if (out / name).exists():
                shutil.copy2(out / name, run / name)
        for d in ("attention", "logs", "verification"):
            if (out / d).exists():
                shutil.copytree(out / d, run / d)
        api.upload_folder(folder_path=tmp, repo_id=training, commit_message="Run records")
    api.upload_file(path_or_fileobj=str(out / "latest.pt"), path_in_repo="latest.pt", repo_id=training,
                    commit_message="Final training state")
    if remote_sha(training, "main", "latest.pt") != sha256(out / "latest.pt"):
        raise RuntimeError("latest.pt upload does not match")
    for name in ("run.json", "metrics.jsonl", "evals.jsonl"):
        if (out / name).exists() and name not in [f.split("/")[-1] for f in api.list_repo_files(training)]:
            raise RuntimeError(f"{name} missing from {training}")
    (out / "UPLOAD_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log("all uploads verified")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)                             # leave the CPUs to training
    mode, folder, out, protocol = sys.argv[1:5]
    {"watch": watch, "finish": finish}[mode](folder, out, protocol)
