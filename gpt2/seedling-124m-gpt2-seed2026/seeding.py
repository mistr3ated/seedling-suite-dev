# Seedling suite (development) — independent seeds
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# The original Seedling runs used one seed (1974) for everything. Audit of the original training.py
# (identical for gpt2, llama, llama-deep, moe and mamba apart from model-specific lines):
#   1. torch.manual_seed(1974) and np.random.seed(1974) are called once, before the model is built.
#      Building the model on the CPU is the only thing that draws from the global generators, so 1974
#      sets the starting weights (and, for Mamba, the random A and dt initialisation).
#   2. The training windows are shuffled by Blocks with its own torch.Generator seeded with 1974 + epoch,
#      so the data order depends only on 1974 and train.bin, never on the global generator.
#   3. The text samples written at each check use generate(..., seed=1974), again with its own generator.
#   4. Nothing else is random during training: dropout is 0, the MoE router has no noise, and the
#      validation windows are a fixed, evenly spaced set.
# Here each role has its own seed. With all four set to 1974 a run is the original run.

import random

import numpy as np
import torch

LEGACY_SEED = 1974
SEED_NAMES = ("init_seed", "data_seed", "train_seed", "sample_seed")

SEED_ROLES = {
    "init_seed": "starting weights: the CPU generator is set to this seed, inside an isolated random state, "
                 "only while the model is built (Mamba's A and dt draws included)",
    "data_seed": "order of the training windows: the shuffle for epoch e uses torch.Generator(data_seed + e)",
    "train_seed": "global torch (CPU and CUDA), NumPy and Python generators during training; no operation "
                  "draws from them in the current models (dropout 0, no router noise), so this seed is "
                  "recorded for any later stochastic operation",
    "sample_seed": "the text samples written at each check (own generator)",
}


def legacy_seeds():
    return {name: LEGACY_SEED for name in SEED_NAMES}


def seed_globals(train_seed):
    """Seeds the global generators. torch.manual_seed also seeds every CUDA device."""
    torch.manual_seed(train_seed)
    np.random.seed(train_seed)
    random.seed(train_seed)


def build_model(model_class, cfg, init_seed):
    """Builds the model on the CPU from init_seed alone and leaves the global random state as it was.
    With init_seed equal to the global seed set just before, this gives exactly the original weights."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(init_seed)
        return model_class(cfg)


def capture_rng():
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
