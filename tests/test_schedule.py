# Checkpoint schedules: the legacy schedule is exactly what the original runs kept; the dense schedule
# contains it, matches gpt2-seed2012 and is aligned by cumulative tokens.

import json
import math
import re

import pytest

from conftest import ARCHS, LEGACY_SIZE, ORIGINAL, ORIGINAL_RUN, SUITE, load_arch
from schedule import EARLY_STEPS, keep_plan

TPS = 262_144


def plan_for(arch, size_name, schedule):
    config, _, _ = load_arch(SUITE / arch / "code")
    size = config.SIZES[size_name]
    max_tokens = size["tokens"]
    keep = size.get("keep_at_tokens", config.TrainConfig.keep_at_tokens)
    return keep_plan(schedule, keep, int(max_tokens // TPS), TPS, max_tokens)


def original_steps(arch):
    """Steps the original run kept: step 0, ceil(t / 262,144) for each recorded keep count, the last step."""
    run = json.load(open(ORIGINAL / ORIGINAL_RUN[arch] / "run.json"))
    tps, max_steps = run["tokens_per_step"], run["max_steps"]
    return {0, max_steps} | {math.ceil(t / tps) for t in run["train_config"]["keep_at_tokens"]}


@pytest.mark.parametrize("arch", ARCHS)
def test_legacy_matches_original_run(arch):
    if not (ORIGINAL / ORIGINAL_RUN[arch] / "run.json").exists():
        pytest.skip("original run.json not on this machine")
    plan = plan_for(arch, LEGACY_SIZE[arch], "legacy")
    assert set(plan) == original_steps(arch)
    assert len(plan) == 11 and set(plan.values()) == {"primary"}


@pytest.mark.parametrize("arch", ("gpt2", "llama", "llama-deep"))
def test_legacy_matches_kept_files(arch):
    kept = ORIGINAL / ORIGINAL_RUN[arch] / "kept"
    if not kept.exists():
        pytest.skip("original kept/ not on this machine")
    steps = {int(re.match(r"step_(\d+)_", p.name).group(1)) for p in kept.glob("step_*.pt")}
    assert set(plan_for(arch, LEGACY_SIZE[arch], "legacy")) == steps


def test_dense_124m_schedule():
    """Step 0, steps 1 ... 128, every 10M to 100M, every 25M to 500M, every 50M to 1B, every 250M to 3B,
    every 500M to 20B, with the original 7B and 15B copies at their exact budget steps: 87 saves."""
    m = 1_000_000
    tokens = ([k * m for k in range(10, 101, 10)] + [k * m for k in range(125, 501, 25)]
              + [k * m for k in range(550, 1001, 50)] + [k * m for k in range(1250, 3000, 250)]
              + [k * m for k in range(3000, 20_001, 500)])
    max_steps = int(20e9 // TPS)
    budgets = {int(b // TPS) for b in (7e9, 15e9)}
    expected = ({0, max_steps} | set(EARLY_STEPS) | budgets
                | {math.ceil(t / TPS) for t in tokens if t not in (7e9, 15e9, 20e9)})
    dense = plan_for("gpt2", "124M", "dense")
    assert set(dense) == expected and len(dense) == 87


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("size_name", ("legacy", "350M", "760M", "1.3B"))
def test_dense_contains_primary_and_is_token_aligned(arch, size_name):
    size_name = LEGACY_SIZE[arch] if size_name == "legacy" else size_name
    config, _, _ = load_arch(SUITE / arch / "code")
    max_tokens = config.SIZES[size_name]["tokens"]
    max_steps = int(max_tokens // TPS)
    legacy, dense = plan_for(arch, size_name, "legacy"), plan_for(arch, size_name, "dense")
    assert set(legacy) <= set(dense)
    assert all(dense[s] == "primary" for s in legacy)
    assert 0 in dense and max_steps in dense and max(dense) == max_steps
    # every dense step is the first step at or past a whole-million token target, or an early step
    for s, kind in dense.items():
        if kind == "dense" and s not in EARLY_STEPS:
            assert any(math.ceil(m * 1e6 / TPS) == s for m in range(10, int(max_tokens // 1e6) + 1))


def test_same_steps_across_architectures():
    """The dense steps are identical for every architecture at a size (Llama's 124M primaries apart)."""
    for size_name in ("350M", "760M", "1.3B"):
        plans = {arch: tuple(plan_for(arch, size_name, "dense").items()) for arch in ARCHS}
        assert len(set(plans.values())) == 1, size_name


def test_counts():
    counts = {s: len(plan_for("gpt2", s, "dense")) for s in ("124M", "350M", "760M", "1.3B")}
    primaries = {s: sum(k == "primary" for k in plan_for("gpt2", s, "dense").values())
                 for s in ("124M", "350M", "760M", "1.3B")}
    assert counts == {"124M": 87, "350M": 61, "760M": 77, "1.3B": 99}, counts
    assert primaries == {"124M": 11, "350M": 8, "760M": 10, "1.3B": 12}, primaries
