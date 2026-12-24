# End-to-end smoke tests on the CPU with the tiny 'smoke' size of every architecture (40 optimiser steps
# of 8 x 64 tokens on this folder's own source code). These check the training code, not the models.

import json
import re
from functools import lru_cache
from pathlib import Path

import pytest
import torch

from conftest import ARCHS, SUITE, load_arch, train
from schedule import keep_plan

STEPS = 40
TPS = 8 * 64


def kept(out):
    return {int(re.match(r"step_(\d+)_", p.name).group(1)): p for p in (Path(out) / "kept").glob("step_*.pt")}


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def jsonl(path):
    return [json.loads(l) for l in open(path)]


@pytest.fixture(scope="module")
def runs(smoke_data, tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")

    @lru_cache(maxsize=None)
    def run(arch, name, *args):
        out = root / arch / name
        return train(arch, smoke_data, out, *args), out
    return run


@pytest.mark.parametrize("arch", ARCHS)
def test_legacy_run_records_and_keeps(arch, runs):
    info, out = runs(arch, "base")
    assert info["seeds"] == {"init_seed": 1974, "data_seed": 1974, "train_seed": 1974, "sample_seed": 1974,
                             "schedule": "legacy"}
    assert set(info["seed_roles"]) == {"init_seed", "data_seed", "train_seed", "sample_seed"}
    assert info["max_steps"] == STEPS and info["tokens_per_step"] == TPS
    assert set(kept(out)) == {0, STEPS}            # no legacy token target falls inside 20,480 tokens
    m = jsonl(out / "metrics.jsonl")
    assert len(m) == STEPS and all(r["train_loss"] == r["train_loss"] for r in m)   # no NaN
    first, last = sum(r["train_loss"] for r in m[:5]) / 5, sum(r["train_loss"] for r in m[-5:]) / 5
    assert last < first - 1.0, (first, last)       # training reduces the loss


@pytest.mark.parametrize("arch", ARCHS)
def test_keep_by_tokens(arch, runs):
    """--keep token counts are kept at the first step reaching them: 1,000 tokens -> step 2, 5,120 -> 10."""
    _, out = runs(arch, "keep", "--keep", "1000,5120,10241")
    assert set(kept(out)) == {0, 2, 10, 21, STEPS}
    for step, p in kept(out).items():
        assert torch.load(p, map_location="cpu", weights_only=False)["tokens"] == step * TPS


@pytest.mark.parametrize("arch", ARCHS)
def test_dense_schedule_and_dtypes(arch, runs):
    info, out = runs(arch, "dense", "--schedule", "dense", "--dense-dtype", "bfloat16")
    plan = {int(s): k for s, k in info["keep_plan"].items()}
    assert plan == keep_plan("dense", (), STEPS, TPS, 512 * 40)
    assert set(plan) == {0, 1, 2, 4, 8, 16, 32, STEPS}
    assert set(kept(out)) == set(plan)
    for step, p in kept(out).items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        dtypes = {v.dtype for v in ck["model"].values() if v.is_floating_point()}
        assert ck["kind"] == plan[step]
        assert dtypes == ({torch.bfloat16} if plan[step] == "dense" else {torch.float32})
    # the dense schedule changes nothing else: final weights equal the legacy run's
    _, base = runs(arch, "base")
    assert equal(weights(kept(out)[STEPS]), weights(kept(base)[STEPS]))


@pytest.mark.parametrize("arch", ARCHS)
def test_identical_seeds_reproduce(arch, runs):
    _, a = runs(arch, "base")
    _, b = runs(arch, "base-again")
    assert equal(weights(kept(a)[STEPS]), weights(kept(b)[STEPS]))
    la = [r["train_loss"] for r in jsonl(a / "metrics.jsonl")]
    lb = [r["train_loss"] for r in jsonl(b / "metrics.jsonl")]
    assert la == lb


@pytest.mark.parametrize("arch", ARCHS)
def test_init_seed_changes_only_the_start(arch, runs):
    _, base = runs(arch, "base")
    _, init = runs(arch, "init2012", "--init-seed", 2012)
    assert not equal(weights(kept(base)[0]), weights(kept(init)[0]))
    # same windows in the same order: the data loader state is identical at every check
    lb = torch.load(base / "latest.pt", map_location="cpu", weights_only=False)["loader"]
    li = torch.load(init / "latest.pt", map_location="cpu", weights_only=False)["loader"]
    assert lb == li


@pytest.mark.parametrize("arch", ARCHS)
def test_data_seed_changes_only_the_order(arch, runs):
    _, base = runs(arch, "base")
    _, data = runs(arch, "data2012", "--data-seed", 2012)
    assert equal(weights(kept(base)[0]), weights(kept(data)[0]))       # same starting weights
    assert not equal(weights(kept(base)[STEPS]), weights(kept(data)[STEPS]))


@pytest.mark.parametrize("arch", ARCHS)
def test_train_and_sample_seeds_change_no_weights(arch, runs):
    """Nothing in training draws from the global generators, so train_seed leaves the run unchanged;
    sample_seed changes only the logged text samples."""
    _, base = runs(arch, "base")
    _, tr = runs(arch, "train7", "--train-seed", 7)
    _, sa = runs(arch, "sample7", "--sample-seed", 7)
    final = weights(kept(base)[STEPS])
    assert equal(final, weights(kept(tr)[STEPS]))
    assert equal(final, weights(kept(sa)[STEPS]))
    sb = [e["samples"] for e in jsonl(base / "evals.jsonl")]
    ss = [e["samples"] for e in jsonl(sa / "evals.jsonl")]
    assert sb != ss


@pytest.mark.parametrize("arch", ARCHS)
def test_resume_is_exact(arch, runs, smoke_data):
    _, base = runs(arch, "base")
    _, out = runs(arch, "stopped", "--stop-at-step", 20)
    assert STEPS not in kept(out)               # stopped before the end
    train(arch, smoke_data, out, "--resume")
    assert equal(weights(kept(out)[STEPS]), weights(kept(base)[STEPS]))
    assert [r["train_loss"] for r in jsonl(out / "metrics.jsonl")] == \
           [r["train_loss"] for r in jsonl(base / "metrics.jsonl")]


@pytest.mark.parametrize("arch", ARCHS)
def test_resume_refuses_other_seeds(arch, runs, smoke_data, tmp_path):
    _, out = runs(arch, "stopped-2", "--stop-at-step", 20)
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    with pytest.raises(AssertionError, match="different seeds"):
        train(arch, smoke_data, copy, "--resume", "--init-seed", 2012)


@pytest.mark.parametrize("arch", ARCHS)
def test_kept_copies_load_with_the_existing_loader(arch, runs, smoke_data):
    """generation.load_model and tokenization.load_tokenizer are what eval/seedling_lm.py and the
    psychometric scripts call; both primary (float32) and dense (bfloat16) copies must load."""
    _, out = runs(arch, "dense", "--schedule", "dense", "--dense-dtype", "bfloat16")
    _, _, generation = load_arch(SUITE / arch / "code")
    tok = __import__("tokenization").load_tokenizer(str(smoke_data))
    for step in (1, STEPS):
        model = generation.load_model(str(kept(out)[step]), torch.device("cpu"))
        assert next(model.parameters()).dtype == torch.float32
        text = generation.generate(model, tok, "The sky is", max_new_tokens=5)
        assert isinstance(text, str)
