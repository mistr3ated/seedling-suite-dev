# Seedling suite — development protocols

## Overview

Protocols, smoke tests and documentation for extending the Seedling suite: larger sizes (350M, 760M, 1.3B),
denser checkpoints and new starting-weight seeds (2012, 2015, 2026). The protocols describe full training runs. Short GPU tests check training, checkpointing and recovery.

Protocols revised 24 Dec 2026, before any training: checkpoints every 10M tokens to 100M (was 10M, 30M, then every 25M).

The experimental manifest (every protocol, its parameters, seeds, checkpoint plan, launch command, cost
estimates and validation status) is in [MANIFEST.md](MANIFEST.md) and `protocols/manifest.json`.

## Benchmark results of the original models

These are the results so far for the models already trained (the five 124M models, seed 1974). This repository contains smoke-tested protocols for larger model sizes of each architecture.

![The five original Seedling models and six open models on standard benchmarks](figures/seedling_suite_model_comparison.png)

## Runs

Each of the five models (gpt2, llama, llama-deep, moe, mamba) has the same runs:

| Size | Seeds | Status |
|---|---|---|
| 124M | 1974 | Trained: the original Seedling runs (not in this repository) |
| 124M | 2012, 2015, 2026 | New: starting weights change, data order stays 1974 |
| 350M, 760M, 1.3B | 1974 | New: one run per size |

That is 30 new runs (6 per model) alongside the 5 originals. Seed 1974 is used by 20 runs in all: the 5
originals and the 15 at the larger sizes. Each model has four seeds at 124M (1974, 2012, 2015, 2026) and one at each larger size.
`../gpt2-seed2012` holds code only, so `seedling-124m-gpt2-seed2012` is a new run.

## GPU smoke tests for scaling

Five checks compare the revised training code with the original models. The other 25 cover planned training runs across five architectures (run 20 Dec 2026).

| Architecture | 124M (Seed 1) | 124M (Seed 2) | 124M (Seed 3) | 350M | 760M | 1.3B |
|---|---|---|---|---|---|---|
| GPT-2 | Pass | Pass | Pass | Pass | Pass | Pass |
| Llama | Pass | Pass | Pass | Pass | Pass | Pass |
| Llama Deep | Pass | Pass | Pass | Pass | Pass | Pass |
| MoE | Pass | Pass | Pass | Pass | Pass | Pass |
| Mamba | Pass | Pass | Pass | Pass | Pass | Pass |

For the 124M models, Seed 1 = 1974, Seed 2 = 2012 and Seed 3 = 2015. All larger models use 1974.

The 124M models trained with Seed 1 serve as reproduction controls. MoE sizes refer to active parameters.

The largest MoE (4.2B total, 1.3B active parameters) required the H200, with peak memory of 95 GiB.

[Detailed results and validation methodology](smoke-tests/README.md)

## Layout

| Folder | Contents |
|---|---|
| `gpt2/`, `llama/`, `llama-deep/`, `moe/`, `mamba/` | One folder per model. Each holds that model's five runs, named as the models will be (MoE names give total and active size, e.g. `seedling-1.1b-a351m-moe-seed1974`), and its shared code: |
| `<model>/seedling-124m-<model>-seed2012/`, `…-seed2015/`, `…-seed2026/` | **One self-contained folder per run**: the new starting-weight seeds at 124M (data order 1974). |
| `<model>/seedling-350m-<model>-seed1974/`, `seedling-760m-…`, `seedling-1.3b-…` | **One self-contained folder per run**: the larger sizes, all with seed 1974 (the original seed) for every role. |
| | Each run folder has its own full copy of the model's code, `run.sh` (the launch command) and `PROTOCOL.md` (parameters, seeds, checkpoints, estimates, status). They are made by `protocols/make_run_folders.py` from `<model>/code/`; regenerate rather than edit them. A run folder differs from `<model>/code/` only in `seeding.py`/`schedule.py` sitting beside `training.py` and in `config.py`'s default seed and schedule (tested). |
| `<model>/code/` | The model's shared code: the source of its run folders and, with all seeds at 1974 and `--schedule legacy`, a reproduction of the original run. `forward_pass.py`, `generation.py`, `optimization.py`, `tokenization.py`, `plots.py`, `requirements.txt` and the tokenizer are copies of the originals, identical apart from the licence line at the top. `config.py` and `training.py` are the originals with the changes listed below. |
| `common/` | `seeding.py` (the four seeds and their roles) and `schedule.py` (legacy and dense checkpoint schedules), shared by every architecture. |
| `protocols/` | `build_manifest.py` (writes `manifest.json` and `MANIFEST.md`), `make_run_folders.py` (writes the run folders), `validation.json` (validation status of each protocol). |
| `tests/` | The test suite (below). |

## Changes from the original code

Apart from the licence line at the top of each file, only `config.py` and `training.py` differ from the originals:

1. **Four independent seeds** (`common/seeding.py`). The original runs used 1974 for everything. In the original code, 1974 set the starting weights (via the global generator, which only model construction draws from), the data order (the loader's own generator, seeded 1974 + epoch) and the text samples (their own generator). Nothing else in training is random: dropout is 0, the MoE router has no noise, and validation uses fixed windows.
   - `--init-seed`: starting weights. The model is built on the CPU from this seed inside an isolated random state, so the global generators are left as they were.
   - `--data-seed`: order of the training windows.
   - `--train-seed`: the global torch (CPU and CUDA), NumPy and Python generators during training. Nothing draws from them today; the seed is there for any later stochastic operation.
   - `--sample-seed`: the text samples written at each check.
   - With all four at 1974 a run is the original run. Every value and its role is written to `run.json`, `latest.pt` and each kept copy.
2. **Checkpoint schedules** (`common/schedule.py`, `--schedule legacy|dense`). A copy is kept at the first step whose cumulative tokens reach a target, as before. Every model and size uses 262,144 tokens per step, so a step is the same text for every model.
   - `legacy`: the original 11 copies, exactly as each original run kept them. seedling-124m-llama was kept at steps 26,703 and 57,221 for 7B and 15B tokens, one step after the other models (26,702 and 57,220), because its run rounded those token counts. Its legacy schedule reproduces that.
   - `dense`: the legacy copies (now called *primary*, always float32) plus steps 1, 2, 4 ... 128, every 10M tokens to 100M, every 25M to 500M, every 50M to 1B, every 250M to 3B and every 500M to the end. At 124M this is 87 saves (79 plus the 8 early steps). Dense copies are weights only, in the size's `dense_dtype`: float32 at 124M, bfloat16 from 350M up. Larger sizes also keep the exact last steps of the smaller budgets (7B, 15B, 20B) as primary copies.
3. **Resume** restores the CPU, CUDA, NumPy and Python random states, and refuses to resume with different seeds or schedule.
4. **Larger sizes** in `SIZES` (`--size 350M|760M|1.3B`) for every architecture, and a tiny `smoke` size used only by the tests. Size entries may set any `ModelConfig` field, `batch_seqs`, `seq_len`, `dense_dtype` and `keep_at_tokens`.
5. **CPU batches are made contiguous** before use. The original code relied on the copy made by `.to()` on a GPU or MPS; on the CPU the strided view failed in `view()`. The data and results are unchanged.
6. `--stop-at-step` (resume tests only) and `--protocol` (recorded in `run.json`).

## Sizes

Shapes, peak learning rates and token budgets follow GPT-3 Medium, Large and XL (Brown et al., 2020, Table 2.1) for every architecture: 7B, 15B and 26B tokens, peak learning rates 3e-4, 2.5e-4 and 2e-4, cosine decay to 10%, 200 warm-up steps and 262,144 tokens per step. The batch is the 124M suite's at every size, which keeps the data order identical across sizes. GPT-3 used larger batches for larger models; this is a documented deviation. Each architecture's shape at a size follows the rule used at 124M:

| Architecture | Rule | 350M / 760M / 1.3B (total parameters) |
|---|---|---|
| gpt2 | GPT-3 shapes (24 layers; 1,024 / 1,536 / 2,048 wide; 16 heads) | 354.9M / 758.8M / 1,313.7M |
| llama | GPT-2 shape, 4 key/value heads, SwiGLU width closest to the GPT-2 size | 350.4M / 756.8M / 1,317.4M |
| llama-deep | Width 3/4 of GPT-3, 64-dim heads, 3 query heads per KV head, depth closest to the GPT-2 size (50 / 50 / 49 layers) | 353.3M / 765.9M / 1,310.5M |
| moe | llama shape, 8 experts of half the SwiGLU width, top-2; matched on **active** parameters | 1,058.4M total, 350.6M active / 2,370.9M, 757.1M / 4,205.5M, 1,317.8M |
| mamba | GPT-3 width, Mamba-2 layers closest to the GPT-2 size (46 / 47 / 47) | 355.2M / 765.5M / 1,317.9M |

**MoE parameter convention:** models are matched on active parameters (those used per token). That matches compute per token and training tokens to the dense models. Total parameters are always reported beside them, because the MoE has about three times the dense model's capacity for storing information. All parameters are trainable. Differences between the MoE and the dense models therefore mix the effect of routing with the effect of extra capacity.

## Launching a run

Copy the run's folder (for example `gpt2/seedling-350m-gpt2-seed1974/`) to a GPU machine and run `RATE=<price per hour> DATA=<token folder> bash run.sh`. The command inside `run.sh`, run from the folder, is the same as this one from `<model>/code/`. On a GPU machine holding the token stream (`train.bin` fingerprint `80002429560:f1c524cd81419e70f80c9fab8b74684c`, `val.bin` and the tokenizer under `/root/data`), from the model's `code/` folder, as listed for each protocol in `MANIFEST.md`:

    python -u training.py --size 350M --schedule dense --init-seed 1974 --data-seed 1974 --train-seed 1974 \
        --sample-seed 1974 --data-dir /root/data --out-dir /root/runs/seedling-350m-gpt2-seed1974 \
        --protocol seedling-350m-gpt2-seed1974 --gpu-cost RATE

**On a RunPod pod:** `pod/start.sh` does everything for one protocol: installs the requirements, downloads and checks the token stream, trains (resuming after an interruption) and uploads every kept copy to Hugging Face as it is saved, checking each upload before deleting the local copy. See the comments at the top of the script.

Mamba on a GPU uses the Triton SSD kernel from `mamba_ssm` v2.2.6 (state-spaces/mamba, Apache-2.0): `pip install mamba-ssm==2.2.6`. Without it, Mamba runs on the slower plain-PyTorch `ssd()`.

**Recovery:** `latest.pt` is written at every check (every 250 steps) with the weights, optimiser, loss scaler, data-loader position and all random states. After an interruption, rerun the same command with `--resume`. Lines in `metrics.jsonl` and `evals.jsonl` after the checkpoint are dropped and training continues bit for bit (tested on the CPU).

## Tests

From this folder, with Python 3.11, PyTorch 2.9.0, NumPy 1.26.4, tokenizers 0.22.2 and pytest 7.4 (the versions used on 20 Dec 2026):

    python -m pytest -q                                    # everything except the real-size tests (~15 min on an M1 Pro)
    python -m pytest tests/test_sizes.py -q -m slow -o addopts=""   # 350M forward/backward on the CPU (~6 GB)
    SEEDLING_STEP0_DIR=<folder with moe_step_000000.pt, mamba_step_000000.pt> python -m pytest tests/test_seeds.py -q

Tests that need the original folders, archived checkpoints or `../eval/.venv` are skipped when those are missing. On the training hardware (Linux x86), add `SEEDLING_BITWISE=1` to require the archived step-0 weights bit for bit.

### Regenerating the GPU smoke-test report

Regenerate the report from the JSON results with `python3 smoke-tests/build_report.py smoke-tests/2026-12-20`.

## Reproducibility limits

Runs are deterministic on the CPU; GPU runs differ slightly between repeats; the 4.2B MoE needs an H200.

## Licensing

Book Content: The text, examples, and educational materials in this book are shared under a Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0). You're welcome to use the ideas, methods, and concepts in your own work, whether that's product development, internal tools, client services, or research. All I ask is that you don't sell or repackage this content as-is, and you credit psychometrics.ai when using it:

Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.

Software Code: All code examples, scripts, and software tools are licensed under the MIT License, allowing you to use, modify, and distribute them freely in both commercial and non-commercial projects.

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

No training data, token files, checkpoints or keys are in this repository.
