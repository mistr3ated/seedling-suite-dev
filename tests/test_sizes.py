# Parameter counts of every protocol, built on PyTorch's meta device (no memory, no weights), and a real
# forward + backward + AdamW step at 350M for the dense architectures on the CPU (marked slow).
# Run the slow test with:  python -m pytest tests/test_sizes.py -q -m slow -o addopts=""

import json

import pytest
import torch

from conftest import ARCHS, LEGACY_SIZE, ORIGINAL, ORIGINAL_RUN, SUITE, load_arch, model_kwargs

GPT2 = {"350M": 354_871_296, "760M": 758_799_360, "1.3B": 1_313_722_368}
EXPECTED = {   # (total, active) measured 20 Dec 2026 with this code
    ("gpt2", "350M"): (354_871_296, 354_871_296), ("gpt2", "760M"): (758_799_360, 758_799_360),
    ("gpt2", "1.3B"): (1_313_722_368, 1_313_722_368),
    ("llama", "350M"): (350_405_632, 350_405_632), ("llama", "760M"): (756_819_456, 756_819_456),
    ("llama", "1.3B"): (1_317_373_952, 1_317_373_952),
    ("llama-deep", "350M"): (353_283_840, 353_283_840), ("llama-deep", "760M"): (765_855_360, 765_855_360),
    ("llama-deep", "1.3B"): (1_310_544_384, 1_310_544_384),
    ("moe", "350M"): (1_058_391_040, 350_602_240), ("moe", "760M"): (2_370_872_832, 757_114_368),
    ("moe", "1.3B"): (4_205_545_472, 1_317_767_168),
    ("mamba", "350M"): (355_160_896, 355_160_896), ("mamba", "760M"): (765_541_744, 765_541_744),
    ("mamba", "1.3B"): (1_317_940_800, 1_317_940_800),
}


def counts(arch, size_name):
    config, fp, _ = load_arch(SUITE / arch / "code")
    with torch.device("meta"):
        m = fp.Seedling(config.ModelConfig(**model_kwargs(config, size_name)))
    total, _ = m.n_params()
    return total, (m.n_active_params() if hasattr(m, "n_active_params") else total)


@pytest.mark.parametrize("arch", ARCHS)
def test_legacy_counts_match_original_runs(arch):
    path = ORIGINAL / ORIGINAL_RUN[arch] / "run.json"
    if not path.exists():
        pytest.skip("original run.json not on this machine")
    run = json.load(open(path))
    total, active = counts(arch, LEGACY_SIZE[arch])
    assert total == run["params"]
    if "active_params" in run:
        assert active == run["active_params"]


@pytest.mark.parametrize("arch,size_name", sorted(EXPECTED))
def test_counts(arch, size_name):
    total, active = counts(arch, size_name)
    assert (total, active) == EXPECTED[(arch, size_name)]
    # active parameters within 1.5% of seedling-gpt2 at the same size (the 124M rule)
    assert abs(active / GPT2[size_name] - 1) < 0.015


@pytest.mark.parametrize("arch", ARCHS)
def test_sizes_share_training_settings(arch):
    config, _, _ = load_arch(SUITE / arch / "code")
    for name, lr, tokens in (("350M", 3e-4, 7e9), ("760M", 2.5e-4, 15e9), ("1.3B", 2e-4, 26e9)):
        s = config.SIZES[name]
        assert (s["lr"], s["tokens"], s["dense_dtype"]) == (lr, tokens, "bfloat16")
        assert 256 % s["micro_batch"] == 0
    assert config.TrainConfig().tokens_per_step == 262_144


@pytest.mark.slow
@pytest.mark.parametrize("arch", ("gpt2", "llama", "llama-deep", "mamba"))
def test_350m_forward_backward_step_on_cpu(arch):
    """Full 350M model, one sequence of 256 tokens: finite loss near ln(vocab), finite gradients, an AdamW
    step that changes the weights. The 350M active MoE model has 1.06B total parameters and exceeds the CPU test memory budget with AdamW."""
    import math
    import sys
    sys.path.insert(0, str(SUITE / arch / "code"))
    config, fp, _ = load_arch(SUITE / arch / "code")
    opt_mod = __import__("optimization")
    sys.path.remove(str(SUITE / arch / "code"))
    from seeding import build_model
    model = build_model(fp.Seedling, config.ModelConfig(**model_kwargs(config, "350M")), 1974)
    tcfg = config.TrainConfig(lr=3e-4)
    opt = opt_mod.make_optimizer(model, tcfg, torch.device("cpu"))
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 50_000, (1, 257), generator=g)
    _, loss = model(x[:, :-1], x[:, 1:])
    assert math.isfinite(loss.item()) and abs(loss.item() - math.log(50_304)) < 1.0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    before = model.E.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, model.E.weight)
