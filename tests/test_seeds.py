# Seeds: each seed controls only its own source of randomness, and the legacy seeds give the original
# starting weights bit for bit.

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import ARCHS, LEGACY_SIZE, ORIGINAL, ORIGINAL_RUN, SUITE, load_arch, model_kwargs
from seeding import build_model, capture_rng, restore_rng, seed_globals

# Archived step-0 copies of moe and mamba are not on the Mac; set SEEDLING_STEP0_DIR to a folder holding
# <arch>_step_000000.pt downloaded from the private Hugging Face archives to include them.
STEP0_DIR = os.environ.get("SEEDLING_STEP0_DIR")
# Set SEEDLING_BITWISE=1 on the training hardware (Linux x86 pod) to require identical bits.
BITWISE = os.environ.get("SEEDLING_BITWISE") == "1"


def tiny(arch):
    config, fp, _ = load_arch(SUITE / arch / "code")
    return fp.Seedling, config.ModelConfig(**model_kwargs(config, "smoke"))


def same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("arch", ARCHS)
def test_init_seed_controls_weights(arch):
    cls, cfg = tiny(arch)
    assert same(build_model(cls, cfg, 2012), build_model(cls, cfg, 2012))
    assert not same(build_model(cls, cfg, 1974), build_model(cls, cfg, 2012))
    assert not same(build_model(cls, cfg, 2012), build_model(cls, cfg, 505))


@pytest.mark.parametrize("arch", ARCHS)
def test_building_leaves_global_rng_untouched(arch):
    cls, cfg = tiny(arch)
    seed_globals(1974)
    before = torch.get_rng_state()
    build_model(cls, cfg, 2012)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("arch", ARCHS)
def test_init_does_not_depend_on_global_seed(arch):
    cls, cfg = tiny(arch)
    seed_globals(1)
    a = build_model(cls, cfg, 2012)
    seed_globals(99)
    b = build_model(cls, cfg, 2012)
    assert same(a, b)


@pytest.mark.parametrize("arch", ARCHS)
def test_legacy_seed_reproduces_original_construction(arch):
    """The original code: torch.manual_seed(1974); np.random.seed(1974); Seedling(cfg). Run with the original
    folder's own code (read only), compared with the new code at full 124M size."""
    if not (ORIGINAL / arch / "forward_pass.py").exists():
        pytest.skip("original code not on this machine")
    oconfig, ofp, _ = load_arch(ORIGINAL / arch)
    torch.manual_seed(1974)
    np.random.seed(1974)
    original = ofp.Seedling(oconfig.ModelConfig(**model_kwargs(oconfig, LEGACY_SIZE[arch])))
    nconfig, nfp, _ = load_arch(SUITE / arch / "code")
    seed_globals(1974)
    new = build_model(nfp.Seedling, nconfig.ModelConfig(**model_kwargs(nconfig, LEGACY_SIZE[arch])), 1974)
    assert same(original, new)


def archived_step0(arch):
    local = ORIGINAL / ORIGINAL_RUN[arch] / "kept" / "step_000000_0M_tokens.pt"
    if local.exists():
        return local
    if STEP0_DIR and (Path(STEP0_DIR) / f"{arch}_step_000000.pt").exists():
        return Path(STEP0_DIR) / f"{arch}_step_000000.pt"
    return None


@pytest.mark.parametrize("arch", ARCHS)
def test_legacy_seed_reproduces_archived_step0(arch):
    """The archived untrained model of each original run, rebuilt bit for bit by the new code with seed 1974."""
    path = archived_step0(arch)
    if path is None:
        pytest.skip("archived step-0 checkpoint not available")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config, fp, _ = load_arch(SUITE / arch / "code")
    model = build_model(fp.Seedling, config.ModelConfig(**ckpt["model_config"]), 1974)
    sd = model.state_dict()
    assert sd.keys() == ckpt["model"].keys()
    diff = max((sd[k] - ckpt["model"][k]).abs().max().item() for k in sd)
    print(f"{arch}: largest difference from the archived step-0 weights {diff:.2e}")
    if BITWISE:
        assert diff == 0.0
    else:
        # The same random numbers, but CPU normal_ differs in the last bit between the Mac (ARM) and the
        # Linux x86 pods the originals were built on (differences about 5e-8 on values about 0.02).
        assert diff < 1e-6


def test_gpt2_seed2012_matches_staged_replica():
    """suite-dev gpt2 with init_seed 2012 builds the same weights as the staged gpt2-seed2012 code."""
    replica = ORIGINAL / "gpt2-seed2012"
    if not replica.exists():
        pytest.skip("gpt2-seed2012 not on this machine")
    rconfig, rfp, _ = load_arch(replica)
    torch.manual_seed(1974)
    np.random.seed(1974)
    with torch.random.fork_rng(devices=[]):          # as in gpt2-seed2012/training.py
        torch.default_generator.manual_seed(2012)
        r = rfp.Seedling(rconfig.ModelConfig(**model_kwargs(rconfig, "124M")))
    nconfig, nfp, _ = load_arch(SUITE / "gpt2" / "code")
    seed_globals(1974)
    n = build_model(nfp.Seedling, nconfig.ModelConfig(**model_kwargs(nconfig, "124M")), 2012)
    assert same(r, n)


def test_data_order_depends_only_on_data_seed(smoke_data):
    """Window order per epoch for a data seed, unaffected by the global generator; a new order each epoch."""
    import sys
    sys.path.insert(0, str(SUITE / "gpt2" / "code"))
    for name in ("config", "forward_pass", "generation", "optimization", "tokenization", "training"):
        sys.modules.pop(name, None)
    import training
    sys.path.remove(str(SUITE / "gpt2" / "code"))
    path = str(smoke_data / "train.bin")

    def order(data_seed, global_seed, n_batches):
        seed_globals(global_seed)
        b = training.Blocks(path, 64, data_seed)
        out = []
        for _ in range(n_batches):
            x, _ = b.next(8, torch.device("cpu"))
            out.append(x)
        return torch.cat(out), b.epoch

    n = training.Blocks(path, 64, 0).n
    batches = n // 8 + 3                              # runs into the second epoch
    a, ep = order(1974, 1, batches)
    assert ep == 1
    b, _ = order(1974, 2, batches)
    c, _ = order(2012, 1, batches)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    first, second = a[: (n // 8) * 8], a[(n // 8) * 8:]
    assert not torch.equal(first[: len(second)], second)


def test_rng_capture_restore_roundtrip():
    seed_globals(5)
    state = capture_rng()
    x = (torch.rand(3), np.random.rand(3))
    restore_rng(state)
    y = (torch.rand(3), np.random.rand(3))
    assert torch.equal(x[0], y[0]) and np.array_equal(x[1], y[1])
