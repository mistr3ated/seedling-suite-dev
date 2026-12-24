# seedling-1.3b-mamba-seed1974

- Kind: scaled
- Architecture: mamba, size 1.3B; model settings {"n_layer": 47, "n_embd": 2048}
- Parameters: 1,317,940,800 (all trainable)
- Training: 26B tokens, 99,182 steps of 262,144 tokens, peak learning rate 0.0002, micro-batch 4 (memory only; does not change training)
- Seeds: init 1974, data 1974, train 1974, sample 1974 (roles in seeding.py)
- Kept copies: 12 primary (float32) + 83 dense (bfloat16); steps in ../../protocols/manifest.json
- Estimates: 521.1 h, $2,304. theoretical: measured seedling-124m-mamba run (38.09 h on H100 SXM) scaled by active parameters x tokens.
- Smoke test: [Passed](../../smoke-tests/2026-12-20/h200/seedling-1.3b-mamba-seed1974.json)
- Full training: **Planned**

Checks passed:
- models build at full size (meta device) with the parameter counts in the manifest, within 1.5% of seedling-gpt2 at each size
- 350M: full-size forward, backward and AdamW step on the CPU for gpt2, llama, llama-deep and mamba (peak 5.5 GB measured)
- architecture code, seeds, dense schedule (bfloat16 dense copies, float32 primary) and resume tested end to end on the tiny smoke size

GPU requirements:
- on the GPU, install mamba_ssm v2.2.6 (state-spaces/mamba, Apache-2.0) for its Triton SSD kernel; without it, training runs on the slower plain-PyTorch ssd()

Launch: `RATE=<price per hour> bash run.sh`

Made by `protocols/make_run_folders.py` from `mamba/code/`; regenerate rather than edit.
