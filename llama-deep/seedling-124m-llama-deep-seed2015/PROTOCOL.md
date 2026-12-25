# seedling-124m-llama-deep-seed2015

- Kind: init-seed-replicate
- Architecture: llama-deep, size small; model settings {"n_layer": 27, "n_head": 9, "n_embd": 576, "n_kv_head": 3, "ffn_hidden": 1536}
- Parameters: 124,558,272 (all trainable)
- Training: 20B tokens, 76,293 steps of 262,144 tokens, peak learning rate 0.0006, micro-batch 16 (memory only; does not change training)
- Seeds: init 2015, data 1974, train 1974, sample 1974 (roles in seeding.py)
- Kept copies: 11 primary (float32) + 76 dense (float32); steps in ../../protocols/manifest.json
- Estimates: 40.9 h, $91. theoretical: measured seedling-124m-llama-deep run (40.9 h on A100 80GB) scaled by active parameters x tokens.
- Smoke test: [Passed](../../smoke-tests/2026-12-20/a100/seedling-124m-llama-deep-seed2015.json)
- Full training: **Planned**

Checks passed:
- init_seed changes only the starting weights: same data loader state at every check, same data seed
- data_seed, train_seed and sample_seed each change only their own part (smoke runs, all 5 architectures)
- gpt2 init_seed 2012 builds exactly the weights of the gpt2-seed2012 reference implementation
- the dense 124M schedule is step 0, steps 1, 2, 4 ... 128, every 10M to 100M, every 25M to 500M, every 50M to 1B, every 250M to 3B and every 500M to 20B (87 saves), and contains the original 11
- dense copies save and load (float32 at 124M); resume refuses a changed seed or schedule

Launch: `RATE=<price per hour> bash run.sh`

Made by `protocols/make_run_folders.py` from `llama-deep/code/`; regenerate rather than edit.
