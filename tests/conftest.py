# Seedling suite (development) — shared test helpers
# Run from suite-dev/:   python -m pytest tests -q
# Tests that need the original Seedling folders (../gpt2 etc.) or archived checkpoints are skipped when
# those files are not present. Nothing here writes outside pytest's temporary directories.

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SUITE = Path(__file__).resolve().parents[1]
ORIGINAL = SUITE.parent                      # the original Seedling folders (read only)
ARCHS = ("gpt2", "llama", "llama-deep", "moe", "mamba")
LEGACY_SIZE = {"gpt2": "124M", "llama": "small", "llama-deep": "small", "moe": "small", "mamba": "small"}
ORIGINAL_RUN = {"gpt2": "gpt2/runs/124M", "llama": "llama/runs/small", "llama-deep": "llama-deep/runs/small",
                "moe": "moe/runs/small", "mamba": "mamba/runs/small"}
MODULES = ("config", "forward_pass", "generation", "optimization", "tokenization", "training", "plots")

sys.path.insert(0, str(SUITE / "common"))
sys.dont_write_bytecode = True     # importing the original folders must not write __pycache__ into them


def load_arch(code_dir):
    """Imports config, forward_pass and generation from one code folder (every folder uses the same names)."""
    for name in MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(code_dir))
    try:
        config = importlib.import_module("config")
        forward_pass = importlib.import_module("forward_pass")
        generation = importlib.import_module("generation")
    finally:
        sys.path.remove(str(code_dir))
    return config, forward_pass, generation


def model_kwargs(config, size_name):
    size = config.SIZES[size_name]
    return {k: v for k, v in size.items() if k in config.ModelConfig.__dataclass_fields__}


@pytest.fixture(scope="session")
def smoke_data(tmp_path_factory):
    """train.bin / val.bin made by tokenizing this folder's own source files with the Seedling tokenizer."""
    d = tmp_path_factory.mktemp("smoke_data")
    for name in MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(SUITE / "gpt2" / "code"))
    tokenization = importlib.import_module("tokenization")
    sys.path.remove(str(SUITE / "gpt2" / "code"))
    tok = tokenization.load_tokenizer(str(SUITE / "gpt2" / "code" / "data"))
    eot = tok.token_to_id("<|endoftext|>")
    ids = []
    for p in sorted(list((SUITE / "common").glob("*.py")) + list(SUITE.glob("*/code/*.py"))):
        ids += tok.encode(p.read_text()).ids + [eot]
    ids = np.array(ids, dtype=np.uint16)
    n_val = len(ids) // 10
    ids[n_val:].tofile(d / "train.bin")
    ids[:n_val].tofile(d / "val.bin")
    (d / "tokenizer").mkdir()
    for f in ("vocab.json", "merges.txt"):
        (d / "tokenizer" / f).write_bytes((SUITE / "gpt2" / "code" / "data" / "tokenizer" / f).read_bytes())
    return d


def train(arch, data_dir, out_dir, *args):
    """One smoke training run of the tiny 'smoke' model on the CPU; returns run.json."""
    cmd = [sys.executable, "-u", str(SUITE / arch / "code" / "training.py"), "--size", "smoke", "--data-dir", str(data_dir),
           "--out-dir", str(out_dir), "--device", "cpu", "--no-compile", "--warmup", "5", "--eval-every", "10",
           "--eval-batches", "2", *map(str, args)]
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run(cmd, cwd=SUITE / arch / "code", capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.load(open(Path(out_dir) / "run.json"))
