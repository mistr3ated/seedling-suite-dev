# seedling-4.2b-a1.3b-moe-seed1974

- Kind: scaled
- Architecture: moe, size 1.3B; model settings {"n_layer": 24, "n_head": 16, "n_embd": 2048, "n_kv_head": 4, "expert_hidden": 3264}
- Parameters: 4,205,545,472 total, 1,317,767,168 active per token (all trainable)
- Training: 26B tokens, 99,182 steps of 262,144 tokens, peak learning rate 0.0002, micro-batch 2 (memory only; does not change training)
- Seeds: init 1974, data 1974, train 1974, sample 1974 (roles in seeding.py)
- Kept copies: 12 primary (float32) + 83 dense (bfloat16); steps in ../../protocols/manifest.json
- Estimates: 371.9 h, $1,674. theoretical: measured seedling-326m-a124m-moe run (27.1 h on H100 SXM) scaled by active parameters x tokens.
- Smoke test: [Passed](../../smoke-tests/2026-12-20/h200/seedling-4.2b-a1.3b-moe-seed1974.json)
- Full training: **Planned**

Checks passed:
- models build at full size (meta device) with the parameter counts in the manifest, within 1.5% of seedling-gpt2 at each size
- 350M: full-size forward, backward and AdamW step on the CPU for gpt2, llama, llama-deep and mamba (peak 5.5 GB measured)
- architecture code, seeds, dense schedule (bfloat16 dense copies, float32 primary) and resume tested end to end on the tiny smoke size

GPU requirements:
- Use the H200 for this configuration. Peak GPU memory reached 95 GiB in the main smoke test.

Launch: `RATE=<price per hour> bash run.sh`

Made by `protocols/make_run_folders.py` from `moe/code/`; regenerate rather than edit.
