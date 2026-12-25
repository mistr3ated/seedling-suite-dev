# seedling-1.1b-a351m-moe-seed1974

- Kind: scaled
- Architecture: moe, size 350M; model settings {"n_layer": 24, "n_head": 16, "n_embd": 1024, "n_kv_head": 4, "expert_hidden": 1600}
- Parameters: 1,058,391,040 total, 350,602,240 active per token (all trainable)
- Training: 7B tokens, 26,702 steps of 262,144 tokens, peak learning rate 0.0003, micro-batch 8 (memory only; does not change training)
- Seeds: init 1974, data 1974, train 1974, sample 1974 (roles in seeding.py)
- Kept copies: 8 primary (float32) + 53 dense (bfloat16); steps in ../../protocols/manifest.json
- Estimates: 26.6 h, $120. theoretical: measured seedling-326m-a124m-moe run (27.1 h on H100 SXM) scaled by active parameters x tokens.
- Smoke test: [Passed](../../smoke-tests/2026-12-20/h100/seedling-1.1b-a351m-moe-seed1974.json)
- Full training: **Planned**

Checks passed:
- models build at full size (meta device) with the parameter counts in the manifest, within 1.5% of seedling-gpt2 at each size
- 350M: full-size forward, backward and AdamW step on the CPU for gpt2, llama, llama-deep and mamba (peak 5.5 GB measured)
- architecture code, seeds, dense schedule (bfloat16 dense copies, float32 primary) and resume tested end to end on the tiny smoke size

Launch: `RATE=<price per hour> bash run.sh`

Made by `protocols/make_run_folders.py` from `moe/code/`; regenerate rather than edit.
