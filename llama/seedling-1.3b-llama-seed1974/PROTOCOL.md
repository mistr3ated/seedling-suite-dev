# seedling-1.3b-llama-seed1974

- Kind: scaled
- Architecture: llama, size 1.3B; model settings {"n_layer": 24, "n_head": 16, "n_embd": 2048, "n_kv_head": 4, "ffn_hidden": 6528}
- Parameters: 1,317,373,952 (all trainable)
- Training: 26B tokens, 99,182 steps of 262,144 tokens, peak learning rate 0.0002, micro-batch 4 (memory only; does not change training)
- Seeds: init 1974, data 1974, train 1974, sample 1974 (roles in seeding.py)
- Kept copies: 12 primary (float32) + 83 dense (bfloat16); steps in ../../protocols/manifest.json
- Estimates: 432.4 h, $961. theoretical: measured seedling-124m-llama run (31.5 h on A100 80GB) scaled by active parameters x tokens.
- Smoke test: [Passed](../../smoke-tests/2026-12-20/a100/seedling-1.3b-llama-seed1974.json)
- Full training: **Planned**

Checks passed:
- models build at full size (meta device) with the parameter counts in the manifest, within 1.5% of seedling-gpt2 at each size
- 350M: full-size forward, backward and AdamW step on the CPU for gpt2, llama, llama-deep and mamba (peak 5.5 GB measured)
- architecture code, seeds, dense schedule (bfloat16 dense copies, float32 primary) and resume tested end to end on the tiny smoke size

Launch: `RATE=<price per hour> bash run.sh`

Made by `protocols/make_run_folders.py` from `llama/code/`; regenerate rather than edit.
