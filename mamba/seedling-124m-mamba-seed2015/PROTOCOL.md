# seedling-124m-mamba-seed2015

- Kind: init-seed-replicate
- Architecture: mamba, size small; model settings {"n_layer": 23, "n_embd": 768}
- Parameters: 125,236,600 (all trainable)
- Training: 20B tokens, 76,293 steps of 262,144 tokens, peak learning rate 0.0006, micro-batch 16 (memory only; does not change training)
- Seeds: init 2015, data 1974, train 1974, sample 1974 (roles in seeding.py)
- Kept copies: 11 primary (float32) + 76 dense (float32); steps in ../../protocols/manifest.json
- Estimates: 38.1 h, $168. theoretical: measured seedling-124m-mamba run (38.09 h on H100 SXM) scaled by active parameters x tokens.
- Smoke test: [Passed](../../smoke-tests/2026-12-20/h100/seedling-124m-mamba-seed2015.json)
- Full training: **Planned**

Checks passed:
- init_seed changes only the starting weights: same data loader state at every check, same data seed
- data_seed, train_seed and sample_seed each change only their own part (smoke runs, all 5 architectures)
- gpt2 init_seed 2012 builds exactly the weights of the gpt2-seed2012 reference implementation
- the dense 124M schedule is step 0, steps 1, 2, 4 ... 128, every 10M to 100M, every 25M to 500M, every 50M to 1B, every 250M to 3B and every 500M to 20B (87 saves), and contains the original 11
- dense copies save and load (float32 at 124M); resume refuses a changed seed or schedule

GPU requirements:
- on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()

Launch: `RATE=<price per hour> bash run.sh`

Made by `protocols/make_run_folders.py` from `mamba/code/`; regenerate rather than edit.
