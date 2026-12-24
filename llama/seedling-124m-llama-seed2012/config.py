# seedling-124m-llama — settings (identical to seedling-124m-gpt2 except the model section)
    # Released under the MIT License (see LICENSE).
    # Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 50_304   # the tokenizer has 50,000 tokens; 304 unused rows round the table up to a multiple of 64 (any such multiple works)
    seq_len: int = 1024        # context length
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    n_kv_head: int = 4         # grouped-query attention: each key/value head is shared by 3 query heads
    ffn_hidden: int = 2432     # SwiGLU width (a multiple of 128): with GQA, the model is the size of seedling-124m-gpt2 (124.8M vs 124.5M)
    rope_base: float = 500_000.0   # RoPE base, as in Llama 3
    norm_eps: float = 1e-5
    dropout: float = 0.0       # each token is seen about once, so there is little to overfit


@dataclass
class DataConfig:
    data_dir: str = "data"
    target_gb: float = 10.0          # GB of OpenWebText text to download
    tokenizer_vocab: int = 50_000
    tokenizer_gb: float = 3.0        # the tokenizer is trained on the first 3 GB (keeps memory use modest)
    val_every_n_docs: int = 200      # every 200th document (0.5%) is held out for validation
    mix_tokens: float = 40e9         # fineweb-mix: training tokens to prepare (enough for sizes up to about 1.5B)


@dataclass
class TrainConfig:
    out_dir: str = "run"
    micro_batch: int = 16            # sequences per forward pass; lower it if the GPU runs out of memory
    grad_accum: int = 16             # 16 x 16 x 1024 = 262,144 tokens per optimiser step
    max_tokens: float = 2.0e9        # total training tokens
    # lr, min_lr, betas and weight_decay follow the GPT-3 125M settings (Brown et al., 2020, Table 2.1)
    lr: float = 6e-4                 # peak learning rate
    min_lr: float = 6e-5             # cosine decay ends at 10% of the peak
    warmup_steps: int = 200
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 250            # optimiser steps between validation checks, samples and checkpoints
    eval_batches: int = 50
    seed: int = 1974                 # the original single seed; recorded only (see the four seeds below)
    # Independent seeds (common/seeding.py). All four at 1974 reproduce the original run.
    init_seed: int = 2012            # starting weights (seedling-124m-llama-seed2012)
    data_seed: int = 1974            # order of the training windows
    train_seed: int = 1974           # global generators during training (nothing draws from them today)
    sample_seed: int = 1974          # text samples written at each check
    schedule: str = "dense"          # kept copies: "legacy" (the original 11) or "dense" (schedule.py)
    dense_dtype: str = "float32"     # dtype of the dense (non-primary) kept copies; primary copies are always float32
    seq_len: int = 1024              # context length (the same for every Seedling model; smaller only in smoke tests)
    compile: bool = True             # torch.compile (CUDA only)
    gpu_cost_per_hour: float = 0.0   # for the cost figure; set to the rental price
    # Models kept at these token counts (plus the untrained model and the final one) for the
    # psychometric analysis of how structure develops during training
    keep_at_tokens: tuple = (1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 6_999_769_088, 1e10, 14_999_879_680)   # seedling-124m-gpt2's kept copies

    @property
    def tokens_per_step(self):
        return self.micro_batch * self.grad_accum * self.seq_len

    @property
    def max_steps(self):
        return max(1, int(self.max_tokens // self.tokens_per_step))


    # Model size for python training.py --size small: the same shape, peak learning rate and 20B-token
    # budget as seedling-124m-gpt2 (GPT-3 Small, Brown et al., 2020, Table 2.1), on the same token stream in the same order.
SIZES = {
    # keep_at_tokens as actually run (runs/small/run.json): 7,000M and 15,000M were rounded to 6,999,770,000 and
    # 14,999,900,000, so seedling-124m-llama was kept at steps 26,703 and 57,221 (the other models at 26,702 and 57,220)
    "small": dict(n_layer=12, n_head=12, n_embd=768, lr=6.0e-4, tokens=20e9, micro_batch=16,
                  keep_at_tokens=(1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 6_999_770_000, 1e10, 14_999_900_000)),
    # Larger sizes (Seedling suite development, 20 Dec 2026). The GPT-2 shape at each size with 4 key/value heads (4 query heads each; 3 at 124M, where 12 heads were split 12/4),
    # and the SwiGLU width (a multiple of 128) that brings the model closest to the GPT-2 size, the rule used at 124M.
    # Peak learning rates and token budgets as for seedling-gpt2 at each size; micro_batch is set for an 80 GB GPU
    # (it only splits each batch to fit in memory and does not change what is trained on).
    "350M": dict(n_layer=24, n_head=16, n_embd=1024, n_kv_head=4, ffn_hidden=3200, lr=3.0e-4, tokens=7e9, micro_batch=16, dense_dtype="bfloat16"),
    "760M": dict(n_layer=24, n_head=16, n_embd=1536, n_kv_head=4, ffn_hidden=4864, lr=2.5e-4, tokens=15e9, micro_batch=8, dense_dtype="bfloat16"),
    "1.3B": dict(n_layer=24, n_head=16, n_embd=2048, n_kv_head=4, ffn_hidden=6528, lr=2.0e-4, tokens=26e9, micro_batch=4, dense_dtype="bfloat16"),
    # Smoke tests only (tests/): a tiny model with short sequences and 8-sequence batches. Never a Seedling model.
    "smoke": dict(n_layer=2, n_head=2, n_embd=64, n_kv_head=1, ffn_hidden=128, seq_len=64, batch_seqs=8, lr=1e-3, tokens=512 * 40, micro_batch=4),
}
