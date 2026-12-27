# The per-run folders (<model>/seedling-<size>-<model>-seed<seed>) made by protocols/make_run_folders.py: each is the shared code with
# only the three intended changes, runs on its own, and trains exactly as the shared code with the protocol's
# settings (smoke size, CPU).

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from conftest import SUITE, train

MANIFEST = json.load(open(SUITE / "protocols" / "manifest.json"))["protocols"]
RUNS = [r for r in MANIFEST if r["kind"] != "legacy-reproduction" and r["full_training"] != "Completed"]
DONE = [r for r in MANIFEST if r["kind"] == "init-seed-replicate" and r["full_training"] == "Completed"]
SAME = ("forward_pass.py", "generation.py", "optimization.py", "tokenization.py", "plots.py", "requirements.txt",
        "convert_to_hf.py", "data/tokenizer/vocab.json", "data/tokenizer/merges.txt")


def test_every_protocol_has_its_folder():
    assert len(RUNS) == 15
    folders = sorted(r["folder"] for r in RUNS)
    assert len(set(folders)) == 15
    assert all(f.split("/")[1] == r["name"] and r["name"].startswith("seedling-") for f, r in zip(folders, sorted(RUNS, key=lambda r: r["folder"])))
    assert all(f.endswith("-seed1974") for f in folders)


def test_trained_seed_runs_moved_to_the_book_repository():
    """The 15 trained 124M seed runs (2012, 2015, 2026) are in ai-psychometrics, no longer here."""
    assert len(DONE) == 15
    for r in DONE:
        assert r["folder"].startswith("https://github.com/mistr3ated/ai-psychometrics/") and r["folder"].endswith(r["name"])
        assert not (SUITE / r["architecture"] / r["name"]).exists()


@pytest.mark.parametrize("r", RUNS, ids=[r["name"] for r in RUNS])
def test_folder_is_shared_code_plus_protocol(r):
    folder, shared = SUITE / r["folder"], SUITE / r["architecture"] / "code"
    for name in SAME:
        if (shared / name).exists():
            assert (folder / name).read_bytes() == (shared / name).read_bytes(), name
    for name in ("seeding.py", "schedule.py"):
        assert (folder / name).read_bytes() == (SUITE / "common" / name).read_bytes()
    diff = [(a, b) for a, b in zip((shared / "training.py").read_text().splitlines(),
                                   (folder / "training.py").read_text().splitlines()) if a != b]
    assert len(diff) == 1 and "common" in diff[0][0]
    diff = [(a, b) for a, b in zip((shared / "config.py").read_text().splitlines(),
                                   (folder / "config.py").read_text().splitlines()) if a != b]
    assert len(diff) == 2 and f"init_seed: int = {r['seeds']['init_seed']}" in diff[0][1] and '"dense"' in diff[1][1]
    run_sh = (folder / "run.sh").read_text()
    assert subprocess.run(["bash", "-n", str(folder / "run.sh")]).returncode == 0
    for flag in (f"--size {r['size']}", "--schedule dense", f"--init-seed {r['seeds']['init_seed']}",
                 "--data-seed 1974", f"--protocol {r['name']}"):
        assert flag in run_sh


@pytest.mark.parametrize("r", RUNS, ids=[r["name"] for r in RUNS])
def test_folder_trains_like_shared_code(r, smoke_data, tmp_path):
    """Run from the folder with its own defaults (no seed or schedule arguments): run.json records the protocol's
    seeds and the dense schedule, and the weights equal the shared code given the same settings."""
    out = tmp_path / "folder"
    cmd = [sys.executable, "-u", "training.py", "--size", "smoke", "--data-dir", str(smoke_data), "--out-dir", str(out),
           "--device", "cpu", "--no-compile", "--warmup", "5", "--eval-every", "10", "--eval-batches", "2"]
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run(cmd, cwd=SUITE / r["folder"], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    info = json.load(open(out / "run.json"))
    assert info["seeds"] == {**r["seeds"], "schedule": "dense"}
    shared = tmp_path / "shared"
    train(r["architecture"], smoke_data, shared, "--schedule", "dense", "--init-seed", r["seeds"]["init_seed"])
    for step in ("000000", "000040"):
        a = torch.load(next((out / "kept").glob(f"step_{step}_*")), weights_only=False)["model"]
        b = torch.load(next((shared / "kept").glob(f"step_{step}_*")), weights_only=False)["model"]
        assert all(torch.equal(a[k], b[k]) for k in a)
