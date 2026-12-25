# GPU smoke tests for scaling

PSYCHOMETRICS.AI / 20 DECEMBER 2026

Thirty configurations were tested on GPUs. The five original models are already trained and serve as controls for the revised training code.

| Purpose | Passed |
| --- | ---: |
| Original model reproduction checks | 5 / 5 |
| New starting seeds at 124M (2012 and 2015) | 10 / 10 |
| Larger models (350M, 760M and 1.3B) | 15 / 15 |
| Total | 30 / 30 |

Use the H200 for the largest MoE (4.2B total, 1.3B active). Its main test peaked at 95 GiB, above the capacity of an 80 GB GPU.

## 1. Five original model reproduction checks

Each check reran the first 250 training steps with seed 1974. Starting weights and first-step losses matched the originals exactly; later losses differ slightly, as expected from GPU non-determinism.

| Model | Step 1 (both) | Initial match | Max abs. diff | Step 250 new | Original | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | 11.00264 | 47 | 0.04057 | 5.87625 | 5.89078 | Pass |
| Llama | 10.96394 | 23 | 0.22379 | 5.34 | 5.34439 | Pass |
| Llama Deep | 10.95025 | 18 | 0.11928 | 5.53917 | 5.50058 | Pass |
| MoE | 10.97236 | 19 | 0.10349 | 5.19832 | 5.21823 | Pass |
| Mamba | 10.98421 | 119 | 0.0415 | 5.20682 | 5.20636 | Pass |

Initial match counts consecutive steps from the start with an absolute loss difference of at most 0.0001. The maximum difference covers all 250 steps. No full reruns are budgeted for these models.

## 2. Twenty-five new configurations

Estimated total for these 25 configurations is 2,898 GPU-hours and USD 9,258. These projections use median throughput after the first 20 steps and the GPU rates below. Actual costs may vary. Each new configuration completed a 100-step main test.

MoE sizes refer to active parameters. Model identifiers give both total and active sizes. Peak memory is measured during the main test.

## Starting seed replicates (10)

| Protocol | GPU | GiB | Tokens/s | Days | USD | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| seedling-124m-gpt2-seed2012 | A100 | 16.7 | 189,112 | 1.2 | 65 | Pass |
| seedling-124m-gpt2-seed2015 | A100 | 16.7 | 188,400 | 1.2 | 65 | Pass |
| seedling-124m-llama-seed2012 | A100 | 17.0 | 178,039 | 1.3 | 69 | Pass |
| seedling-124m-llama-seed2015 | A100 | 17.0 | 177,654 | 1.3 | 69 | Pass |
| seedling-124m-llama-deep-seed2012 | A100 | 19.9 | 137,366 | 1.7 | 90 | Pass |
| seedling-124m-llama-deep-seed2015 | A100 | 19.9 | 138,126 | 1.7 | 89 | Pass |
| seedling-326m-a124m-moe-seed2012 | H100 | 25.6 | 207,365 | 1.1 | 118 | Pass |
| seedling-326m-a124m-moe-seed2015 | H100 | 25.6 | 205,766 | 1.1 | 119 | Pass |
| seedling-124m-mamba-seed2012 | H100 | 25.1 | 148,366 | 1.6 | 166 | Pass |
| seedling-124m-mamba-seed2015 | H100 | 25.1 | 148,938 | 1.6 | 165 | Pass |

## Larger models (15)

| Protocol | GPU | GiB | Tokens/s | Days | USD | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| seedling-350m-gpt2-seed1974 | A100 | 28.6 | 72,404 | 1.1 | 60 | Pass |
| seedling-760m-gpt2-seed1974 | A100 | 32.6 | 36,320 | 4.8 | 255 | Pass |
| seedling-1.3b-gpt2-seed1974 | A100 | 35.7 | 20,094 | 15.0 | 798 | Pass |
| seedling-350m-llama-seed1974 | A100 | 30.6 | 70,376 | 1.2 | 61 | Pass |
| seedling-760m-llama-seed1974 | A100 | 29.7 | 34,922 | 5.0 | 265 | Pass |
| seedling-1.3b-llama-seed1974 | A100 | 36.6 | 20,169 | 14.9 | 795 | Pass |
| seedling-350m-llama-deep-seed1974 | A100 | 23.4 | 52,894 | 1.5 | 82 | Pass |
| seedling-760m-llama-deep-seed1974 | A100 | 26.6 | 25,812 | 6.7 | 358 | Pass |
| seedling-1.3b-llama-deep-seed1974 | A100 | 35.3 | 15,503 | 19.4 | 1,034 | Pass |
| seedling-1.1b-a351m-moe-seed1974 | H100 | 37.0 | 76,858 | 1.1 | 112 | Pass |
| seedling-2.4b-a757m-moe-seed1974 | H100 | 59.4 | 39,177 | 4.4 | 470 | Pass |
| seedling-4.2b-a1.3b-moe-seed1974 | H200 | 95.1 | 22,818 | 13.2 | 1,687 | Pass |
| seedling-350m-mamba-seed1974 | H100 | 43.5 | 62,445 | 1.3 | 138 | Pass |
| seedling-760m-mamba-seed1974 | H100 | 41.0 | 38,281 | 4.5 | 481 | Pass |
| seedling-1.3b-mamba-seed1974 | H200 | 40.9 | 23,370 | 12.9 | 1,647 | Pass |

## 3. Validation method

Each test used the original training token file, verified by fingerprint. Two builds with the same seed had to produce identical starting weights. The 124M seed replicates also had to differ from the original weights. Training loss had to stay finite and average less over the final ten steps than over the first ten.

The checks verified checkpoint timing, token counts and precision. A saved checkpoint was loaded and used to generate text. Each configuration ran again for 40 steps, then separately for 20 steps followed by a restart to step 40.

Repeat and resume columns show maximum absolute loss differences. Repeat compares the first 40 steps with the main run. Resume compares steps 21–40 with the uninterrupted repeat. The allowed resume difference was five times the larger of the repeat difference and 0.001.

Short tests cannot establish convergence, final model quality or psychometric findings.

## 4. Detailed results

| Original control | GPU | GiB | Tokens/s |
| --- | ---: | ---: | ---: |
| seedling-124m-gpt2-legacy-reproduction | A100 | 16.7 | 160,910 |
| seedling-124m-llama-legacy-reproduction | A100 | 16.9 | 177,707 |
| seedling-124m-llama-deep-legacy-reproduction | A100 | 26.0 | 137,348 |
| seedling-326m-a124m-moe-legacy-reproduction | H100 | 25.6 | 208,344 |
| seedling-124m-mamba-legacy-reproduction | H100 | 25.1 | 148,960 |

## Original controls — checkpoint and recovery checks

| Identifier | Weights | Saves | Load | Repeat | Resume |
| --- | ---: | ---: | ---: | ---: | ---: |
| seedling-124m-gpt2-legacy-reproduction | Match | 3 | Pass | 3e-05 | 5e-05 |
| seedling-124m-llama-legacy-reproduction | Match | 3 | Pass | 0.00151 | 0.00176 |
| seedling-124m-llama-deep-legacy-reproduction | Match | 3 | Pass | 0.0033 | 0.00326 |
| seedling-326m-a124m-moe-legacy-reproduction | Match | 3 | Pass | 0.0204 | 0.03767 |
| seedling-124m-mamba-legacy-reproduction | Match | 3 | Pass | 0.0 | 2e-05 |

## New runs — checkpoint and recovery checks

| Identifier | Weights | Saves | Load | Repeat | Resume |
| --- | ---: | ---: | ---: | ---: | ---: |
| seedling-124m-gpt2-seed2012 | Match | 10 | Pass | 0.00013 | 6e-05 |
| seedling-124m-gpt2-seed2015 | Match | 10 | Pass | 3e-05 | 4e-05 |
| seedling-350m-gpt2-seed1974 | Match | 10 | Pass | 0.00022 | 0.00029 |
| seedling-760m-gpt2-seed1974 | Match | 10 | Pass | 0.00605 | 0.0012 |
| seedling-1.3b-gpt2-seed1974 | Match | 10 | Pass | 0.08222 | 0.05006 |
| seedling-124m-llama-seed2012 | Match | 10 | Pass | 0.00037 | 0.00018 |
| seedling-124m-llama-seed2015 | Match | 10 | Pass | 0.00017 | 0.00019 |
| seedling-350m-llama-seed1974 | Match | 10 | Pass | 0.00037 | 0.00037 |
| seedling-760m-llama-seed1974 | Match | 10 | Pass | 0.01453 | 0.00883 |
| seedling-1.3b-llama-seed1974 | Match | 10 | Pass | 0.04387 | 0.04234 |
| seedling-124m-llama-deep-seed2012 | Match | 10 | Pass | 0.0016 | 0.00088 |
| seedling-124m-llama-deep-seed2015 | Match | 10 | Pass | 0.00054 | 0.00023 |
| seedling-350m-llama-deep-seed1974 | Match | 10 | Pass | 0.00055 | 0.00437 |
| seedling-760m-llama-deep-seed1974 | Match | 10 | Pass | 0.00327 | 0.00308 |
| seedling-1.3b-llama-deep-seed1974 | Match | 10 | Pass | 0.00999 | 0.02802 |
| seedling-326m-a124m-moe-seed2012 | Match | 10 | Pass | 0.01511 | 0.03557 |
| seedling-326m-a124m-moe-seed2015 | Match | 10 | Pass | 0.01053 | 0.01301 |
| seedling-1.1b-a351m-moe-seed1974 | Match | 10 | Pass | 0.00837 | 0.00673 |
| seedling-2.4b-a757m-moe-seed1974 | Match | 10 | Pass | 0.05747 | 0.05778 |
| seedling-4.2b-a1.3b-moe-seed1974 | Match | 10 | Pass | 0.05765 | 0.06904 |
| seedling-124m-mamba-seed2012 | Match | 10 | Pass | 6e-05 | 4e-05 |
| seedling-124m-mamba-seed2015 | Match | 10 | Pass | 8e-05 | 2e-05 |
| seedling-350m-mamba-seed1974 | Match | 10 | Pass | 0.00017 | 0.00025 |
| seedling-760m-mamba-seed1974 | Match | 10 | Pass | 0.00016 | 0.00268 |
| seedling-1.3b-mamba-seed1974 | Match | 10 | Pass | 0.0 | 0.0 |

Weights compares two builds with the same seed. Saves counts checkpoints verified during the main test. All scheduled checks passed.

## 5. Test environments

| GPU | Python | PyTorch | CUDA | USD/hour | Token file |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA A100-SXM4-80GB | 3.12.3 | 2.8.0+cu129 | 12.9 | 2.22 | Match |
| NVIDIA H100 80GB HBM3 | 3.12.3 | 2.8.0+cu129 | 12.9 | 4.42 | Match |
| NVIDIA H200 | 3.12.3 | 2.8.0+cu129 | 12.9 | 5.33 | Match |

Local CPU tests covered seed handling, model sizes, checkpoint schedules, recovery and evaluation. The recorded test suite had 190 passes with four slow tests deselected. All four passed separately. The run-folder suite also passed all 51 tests after the folders were renamed.

The [A100](2026-12-20/a100/), [H100](2026-12-20/h100/) and [H200](2026-12-20/h200/) folders contain the JSON results and environment records. Five logs per configuration are retained locally.
