# Seedling suite — experimental manifest

**20 models have completed full training. 15 additional runs are planned.** 30 of 30 GPU-tested configurations passed [GPU smoke testing](smoke-tests/README.md).

Completed refers to the original models trained with seed 1974 and the 124M starting-weight seeds 2012, 2015 and 2026, whose run folders are now in the book repository (ai-psychometrics). The reproduction checks repeated the first 250 training steps. Each smoke-test result links to its GPU record.

Parameter counts and checkpoint plans come from the model code. Cost estimates scale from the original 124M runs. The smoke-test report gives separate projections based on GPU throughput.

| Protocol | Smoke test | Full training | Kind | Params (total / active) | Tokens | Seeds (init / data) | Kept (primary + dense) | Cost est. |
|---|---|---|---|---|---|---|---|---|
| [`seedling-124m-gpt2-legacy-reproduction`](gpt2/code/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-gpt2-legacy-reproduction.json) | Completed | legacy-reproduction | 124.5M | 20B | 1974 / 1974 | 11 + 0 | $66 |
| [`seedling-124m-gpt2-seed2012`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/gpt2/seedling-124m-gpt2-seed2012/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-gpt2-seed2012.json) | Completed | init-seed-replicate | 124.5M | 20B | 2012 / 1974 | 11 + 76 | $66 |
| [`seedling-124m-gpt2-seed2015`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/gpt2/seedling-124m-gpt2-seed2015/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-gpt2-seed2015.json) | Completed | init-seed-replicate | 124.5M | 20B | 2015 / 1974 | 11 + 76 | $66 |
| [`seedling-124m-gpt2-seed2026`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/gpt2/seedling-124m-gpt2-seed2026/) |  | Completed | init-seed-replicate | 124.5M | 20B | 2026 / 1974 | 11 + 76 | $66 |
| [`seedling-350m-gpt2-seed1974`](gpt2/seedling-350m-gpt2-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-350m-gpt2-seed1974.json) | Planned | scaled | 354.9M | 7B | 1974 / 1974 | 8 + 53 | $66 |
| [`seedling-760m-gpt2-seed1974`](gpt2/seedling-760m-gpt2-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-760m-gpt2-seed1974.json) | Planned | scaled | 758.8M | 15B | 1974 / 1974 | 10 + 67 | $301 |
| [`seedling-1.3b-gpt2-seed1974`](gpt2/seedling-1.3b-gpt2-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-1.3b-gpt2-seed1974.json) | Planned | scaled | 1,313.7M | 26B | 1974 / 1974 | 12 + 87 | $902 |
| [`seedling-124m-llama-legacy-reproduction`](llama/code/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-llama-legacy-reproduction.json) | Completed | legacy-reproduction | 124.8M | 20B | 1974 / 1974 | 11 + 0 | $70 |
| [`seedling-124m-llama-seed2012`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/llama/seedling-124m-llama-seed2012/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-llama-seed2012.json) | Completed | init-seed-replicate | 124.8M | 20B | 2012 / 1974 | 11 + 76 | $70 |
| [`seedling-124m-llama-seed2015`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/llama/seedling-124m-llama-seed2015/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-llama-seed2015.json) | Completed | init-seed-replicate | 124.8M | 20B | 2015 / 1974 | 11 + 76 | $70 |
| [`seedling-124m-llama-seed2026`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/llama/seedling-124m-llama-seed2026/) |  | Completed | init-seed-replicate | 124.8M | 20B | 2026 / 1974 | 11 + 76 | $70 |
| [`seedling-350m-llama-seed1974`](llama/seedling-350m-llama-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-350m-llama-seed1974.json) | Planned | scaled | 350.4M | 7B | 1974 / 1974 | 8 + 53 | $69 |
| [`seedling-760m-llama-seed1974`](llama/seedling-760m-llama-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-760m-llama-seed1974.json) | Planned | scaled | 756.8M | 15B | 1974 / 1974 | 10 + 67 | $319 |
| [`seedling-1.3b-llama-seed1974`](llama/seedling-1.3b-llama-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-1.3b-llama-seed1974.json) | Planned | scaled | 1,317.4M | 26B | 1974 / 1974 | 12 + 87 | $961 |
| [`seedling-124m-llama-deep-legacy-reproduction`](llama-deep/code/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-llama-deep-legacy-reproduction.json) | Completed | legacy-reproduction | 124.6M | 20B | 1974 / 1974 | 11 + 0 | $91 |
| [`seedling-124m-llama-deep-seed2012`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/llama-deep/seedling-124m-llama-deep-seed2012/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-llama-deep-seed2012.json) | Completed | init-seed-replicate | 124.6M | 20B | 2012 / 1974 | 11 + 76 | $91 |
| [`seedling-124m-llama-deep-seed2015`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/llama-deep/seedling-124m-llama-deep-seed2015/) | [Passed](smoke-tests/2026-12-20/a100/seedling-124m-llama-deep-seed2015.json) | Completed | init-seed-replicate | 124.6M | 20B | 2015 / 1974 | 11 + 76 | $91 |
| [`seedling-124m-llama-deep-seed2026`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/llama-deep/seedling-124m-llama-deep-seed2026/) |  | Completed | init-seed-replicate | 124.6M | 20B | 2026 / 1974 | 11 + 76 | $91 |
| [`seedling-350m-llama-deep-seed1974`](llama-deep/seedling-350m-llama-deep-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-350m-llama-deep-seed1974.json) | Planned | scaled | 353.3M | 7B | 1974 / 1974 | 8 + 53 | $90 |
| [`seedling-760m-llama-deep-seed1974`](llama-deep/seedling-760m-llama-deep-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-760m-llama-deep-seed1974.json) | Planned | scaled | 765.9M | 15B | 1974 / 1974 | 10 + 67 | $418 |
| [`seedling-1.3b-llama-deep-seed1974`](llama-deep/seedling-1.3b-llama-deep-seed1974/) | [Passed](smoke-tests/2026-12-20/a100/seedling-1.3b-llama-deep-seed1974.json) | Planned | scaled | 1,310.5M | 26B | 1974 / 1974 | 12 + 87 | $1,241 |
| [`seedling-326m-a124m-moe-legacy-reproduction`](moe/code/) | [Passed](smoke-tests/2026-12-20/h100/seedling-326m-a124m-moe-legacy-reproduction.json) | Completed | legacy-reproduction | 326.6M / 124.8M | 20B | 1974 / 1974 | 11 + 0 | $122 |
| [`seedling-326m-a124m-moe-seed2012`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/moe/seedling-326m-a124m-moe-seed2012/) | [Passed](smoke-tests/2026-12-20/h100/seedling-326m-a124m-moe-seed2012.json) | Completed | init-seed-replicate | 326.6M / 124.8M | 20B | 2012 / 1974 | 11 + 76 | $122 |
| [`seedling-326m-a124m-moe-seed2015`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/moe/seedling-326m-a124m-moe-seed2015/) | [Passed](smoke-tests/2026-12-20/h100/seedling-326m-a124m-moe-seed2015.json) | Completed | init-seed-replicate | 326.6M / 124.8M | 20B | 2015 / 1974 | 11 + 76 | $122 |
| [`seedling-326m-a124m-moe-seed2026`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/moe/seedling-326m-a124m-moe-seed2026/) |  | Completed | init-seed-replicate | 326.6M / 124.8M | 20B | 2026 / 1974 | 11 + 76 | $122 |
| [`seedling-1.1b-a351m-moe-seed1974`](moe/seedling-1.1b-a351m-moe-seed1974/) | [Passed](smoke-tests/2026-12-20/h100/seedling-1.1b-a351m-moe-seed1974.json) | Planned | scaled | 1,058.4M / 350.6M | 7B | 1974 / 1974 | 8 + 53 | $120 |
| [`seedling-2.4b-a757m-moe-seed1974`](moe/seedling-2.4b-a757m-moe-seed1974/) | [Passed](smoke-tests/2026-12-20/h100/seedling-2.4b-a757m-moe-seed1974.json) | Planned | scaled | 2,370.9M / 757.1M | 15B | 1974 / 1974 | 10 + 67 | $555 |
| [`seedling-4.2b-a1.3b-moe-seed1974`](moe/seedling-4.2b-a1.3b-moe-seed1974/) | [Passed](smoke-tests/2026-12-20/h200/seedling-4.2b-a1.3b-moe-seed1974.json) | Planned | scaled | 4,205.5M / 1,317.8M | 26B | 1974 / 1974 | 12 + 87 | $1,674 |
| [`seedling-124m-mamba-legacy-reproduction`](mamba/code/) | [Passed](smoke-tests/2026-12-20/h100/seedling-124m-mamba-legacy-reproduction.json) | Completed | legacy-reproduction | 125.2M | 20B | 1974 / 1974 | 11 + 0 | $168 |
| [`seedling-124m-mamba-seed2012`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/mamba/seedling-124m-mamba-seed2012/) | [Passed](smoke-tests/2026-12-20/h100/seedling-124m-mamba-seed2012.json) | Completed | init-seed-replicate | 125.2M | 20B | 2012 / 1974 | 11 + 76 | $168 |
| [`seedling-124m-mamba-seed2015`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/mamba/seedling-124m-mamba-seed2015/) | [Passed](smoke-tests/2026-12-20/h100/seedling-124m-mamba-seed2015.json) | Completed | init-seed-replicate | 125.2M | 20B | 2015 / 1974 | 11 + 76 | $168 |
| [`seedling-124m-mamba-seed2026`](https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling/mamba/seedling-124m-mamba-seed2026/) |  | Completed | init-seed-replicate | 125.2M | 20B | 2026 / 1974 | 11 + 76 | $168 |
| [`seedling-350m-mamba-seed1974`](mamba/seedling-350m-mamba-seed1974/) | [Passed](smoke-tests/2026-12-20/h100/seedling-350m-mamba-seed1974.json) | Planned | scaled | 355.2M | 7B | 1974 / 1974 | 8 + 53 | $167 |
| [`seedling-760m-mamba-seed1974`](mamba/seedling-760m-mamba-seed1974/) | [Passed](smoke-tests/2026-12-20/h100/seedling-760m-mamba-seed1974.json) | Planned | scaled | 765.5M | 15B | 1974 / 1974 | 10 + 67 | $772 |
| [`seedling-1.3b-mamba-seed1974`](mamba/seedling-1.3b-mamba-seed1974/) | [Passed](smoke-tests/2026-12-20/h200/seedling-1.3b-mamba-seed1974.json) | Planned | scaled | 1,317.9M | 26B | 1974 / 1974 | 12 + 87 | $2,304 |

New protocols: 15. Estimated cost $9,959 (theoretical).

## Seeds

- `init_seed`: starting weights: the CPU generator is set to this seed, inside an isolated random state, only while the model is built (Mamba's A and dt draws included)
- `data_seed`: order of the training windows: the shuffle for epoch e uses torch.Generator(data_seed + e)
- `train_seed`: global torch (CPU and CUDA), NumPy and Python generators during training; no operation draws from them in the current models (dropout 0, no router noise), so this seed is recorded for any later stochastic operation
- `sample_seed`: the text samples written at each check (own generator)

## Supporting checks

**legacy-reproduction**

- checkpoint schedule equals the steps each original run kept (run.json, all 5; kept/ files for gpt2, llama, llama-deep)
- starting weights built by the new code with seed 1974 are bit-for-bit those of the original code on the same machine (all 5, full 124M size)
- starting weights match the archived step-0 checkpoints to floating-point precision (same random numbers)
- parameter counts equal those recorded in each original run.json
- smoke training on the CPU (tiny model): loss falls, identical seeds give identical runs, resume is bit-for-bit, kept copies load in the unchanged eval adapter

**init-seed-replicate**

- init_seed changes only the starting weights: same data loader state at every check, same data seed
- data_seed, train_seed and sample_seed each change only their own part (smoke runs, all 5 architectures)
- gpt2 init_seed 2012 builds exactly the weights of the gpt2-seed2012 reference implementation
- the dense 124M schedule is step 0, steps 1, 2, 4 ... 128, every 10M to 100M, every 25M to 500M, every 50M to 1B, every 250M to 3B and every 500M to 20B (87 saves), and contains the original 11
- dense copies save and load (float32 at 124M); resume refuses a changed seed or schedule

**scaled**

- models build at full size (meta device) with the parameter counts in the manifest, within 1.5% of seedling-gpt2 at each size
- 350M: full-size forward, backward and AdamW step on the CPU for gpt2, llama, llama-deep and mamba (peak 5.5 GB measured)
- architecture code, seeds, dense schedule (bfloat16 dense copies, float32 primary) and resume tested end to end on the tiny smoke size

## GPU requirements

- `seedling-4.2b-a1.3b-moe-seed1974`: Use the H200 for this configuration. Peak GPU memory reached 95 GiB in the main smoke test.
- `seedling-124m-mamba-seed2012`: on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()
- `seedling-124m-mamba-seed2015`: on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()
- `seedling-350m-mamba-seed1974`: on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()
- `seedling-760m-mamba-seed1974`: on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()
- `seedling-1.3b-mamba-seed1974`: on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()
- `seedling-124m-mamba-legacy-reproduction`: on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()
- `seedling-124m-mamba-seed2026`: on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()
