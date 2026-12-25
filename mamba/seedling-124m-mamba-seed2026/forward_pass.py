# seedling-124m-mamba — the model (forward pass): a Mamba-2 language model with no attention
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# Every layer is a Mamba-2 block (Dao & Gu, 2024), a selective state space model (Gu & Dao, 2023). There is no
# attention and no separate feed-forward layer: each token's information reaches later tokens only through a
# hidden state of fixed size that is updated one position at a time,
#     h_t = a_t h_(t-1) + dt_t B_t x_t,      y_t = C_t h_t + D x_t,
# where the decay a_t = exp(dt_t A), the step size dt_t and the vectors B_t and C_t are all computed from the
# current token ('selective'). The recurrence is computed in chunks of 256 positions with matrix products
# (the state space duality, SSD, algorithm of Dao & Gu, 2024, section 6), which gives the same result as
# running it one position at a time.
#
# Written out for all positions at once, the recurrence is a masked matrix applied to x: y = M x, with
# M[i, j] = C_i . B_j  x  exp(dt_(j+1) A + ... + dt_i A)  x  dt_j  for j <= i and 0 otherwise. M plays the part of
# the attention weights (Dao & Gu, 2024, section 3), so the attention figures show M for each head.
#
# Shared with seedling-124m-llama: RMSNorm with pre-normalisation, no position embeddings, no bias terms in the
# linear layers, the output layer tied to the input embedding, 768 dimensions, the tokenizer and all training
# settings. Mamba-2 settings follow the released mamba2-130m model: state size 128, expansion 2, head size 64,
# convolution width 4. With 23 layers the model has 125.2M parameters (seedling-124m-llama 124.8M).

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig

# On a GPU the SSD layer runs on the Triton kernels of Dao & Gu (2024), available from state-spaces/mamba
# v2.2.6 (Apache-2.0); they compute the same thing as ssd() below, which is used everywhere else.
try:
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined as SSD_KERNEL
except ImportError:
    SSD_KERNEL = None


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * g: LayerNorm without subtracting the mean and without a shift."""

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.g


def segsum(x):
    """For x of length T on the last axis: out[..., i, j] = x[j+1] + ... + x[i] for j <= i, and -inf above the
    diagonal, so exp(out) is the decay from position j to position i (1 on the diagonal, 0 for future positions)."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)                                  # (..., T, T), x[k] in row k
    below = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    out = torch.cumsum(x.masked_fill(~below, 0), dim=-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return out.masked_fill(~keep, -torch.inf)


def ssd(X, A, B, C, chunk):
    """The SSD algorithm (Dao & Gu, 2024, section 6 and Listing 1). X: (b, T, h, p) inputs already multiplied
    by dt; A: (b, T, h) log decays dt * A; B, C: (b, T, h, n). T must be a multiple of chunk.
    1) outputs within each chunk as a masked matrix product; 2) the state at the end of each chunk;
    3) the states carried from chunk to chunk; 4) each chunk's outputs from the carried-in state."""
    b, T, h, p = X.shape
    c = T // chunk
    X, B, C = (t.reshape(b, c, chunk, *t.shape[2:]) for t in (X, B, C))
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)                     # (b, h, c, l)
    A_cum = torch.cumsum(A, dim=-1)
    L = torch.exp(segsum(A))                                              # (b, h, c, l, l)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)
    decay_states = torch.exp(A_cum[..., -1:] - A_cum)                     # decay from each position to the chunk end
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cum[..., -1], (1, 0))))        # (b, h, c+1, c+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(A_cum))
    return (Y_diag + Y_off).reshape(b, T, h, p)


class Mamba2(nn.Module):
    """One Mamba-2 mixer (Dao & Gu, 2024, Figure 6): one input projection gives z (the gate), x, B, C and dt;
    x, B and C pass through a short causal convolution and SiLU; the SSD layer mixes x across positions;
    the result is gated by SiLU(z), normalised (RMSNorm) and projected back to the residual stream."""

    def __init__(self, cfg):
        super().__init__()
        d_inner = cfg.expand * cfg.n_embd
        self.d_inner, self.d_state, self.headdim = d_inner, cfg.d_state, cfg.headdim
        self.n_heads = d_inner // cfg.headdim
        self.chunk = cfg.chunk
        conv_dim = d_inner + 2 * cfg.d_state                              # x, B and C (one group of B and C)
        self.in_proj = nn.Linear(cfg.n_embd, 2 * d_inner + 2 * cfg.d_state + self.n_heads, bias=False)
        self.conv = nn.Conv1d(conv_dim, conv_dim, cfg.d_conv, groups=conv_dim, padding=cfg.d_conv - 1)
        # Initialisation as in Gu & Dao (2023) and Dao & Gu (2024): A in [-16, -1], dt in [0.001, 0.1], D = 1
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1, 16)))
        dt = torch.exp(torch.empty(self.n_heads).uniform_(math.log(1e-3), math.log(1e-1))).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))    # softplus(dt_bias) = dt
        self.D = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNorm(d_inner, cfg.norm_eps)
        self.out_proj = nn.Linear(d_inner, cfg.n_embd, bias=False)
        self.out_proj.residual = True

    def forward(self, u, return_weights=False):
        b, T, _ = u.shape
        z, xBC, dt = self.in_proj(u).split([self.d_inner, self.d_inner + 2 * self.d_state, self.n_heads], dim=-1)
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2))    # causal: trim the right padding
        x, B, C = xBC.split([self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias)                        # (b, T, h)
        A = -torch.exp(self.A_log.float())                                # (h,)
        x = x.reshape(b, T, self.n_heads, self.headdim)
        if SSD_KERNEL is not None and x.is_cuda:
            # same computation with the authors' GPU kernel (Triton), several times faster than ssd() below
            y = SSD_KERNEL(x, dt, A, B[:, :, None], C[:, :, None], chunk_size=self.chunk, D=self.D.float())
            y = y.reshape(b, T, self.d_inner).type_as(u)
        else:
            pad = -T % self.chunk                                         # padding at the end does not affect earlier positions
            Xs, As, Bs, Cs = (F.pad(t.float(), (0, 0) * (t.dim() - 2) + (0, pad)) if pad else t.float() for t in
                              (x * dt[..., None], dt * A, B[:, :, None].expand(b, T, self.n_heads, self.d_state),
                               C[:, :, None].expand(b, T, self.n_heads, self.d_state)))
            y = ssd(Xs, As, Bs, Cs, self.chunk)[:, :T]
            y = (y + x.float() * self.D[:, None]).reshape(b, T, self.d_inner).type_as(u)
        y = self.norm(y * F.silu(z))
        weights = None
        if return_weights:   # the matrix M (see the top of the file), per head; used only for the figures
            Af = (dt * A).permute(0, 2, 1)                                # (b, h, T)
            decay = torch.exp(segsum(Af))                                 # (b, h, T, T)
            weights = (C.float() @ B.float().transpose(1, 2))[:, None] * decay * dt.permute(0, 2, 1)[:, :, None, :]
        return self.out_proj(y), weights


class Block(nn.Module):
    """One layer with pre-RMSNorm: X + Mamba2(RMSNorm(X))."""

    def __init__(self, cfg):
        super().__init__()
        self.ln = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mixer = Mamba2(cfg)

    def forward(self, X, return_weights=False):
        O, weights = self.mixer(self.ln(X), return_weights)
        return X + O, weights


class Seedling(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.E = nn.Embedding(cfg.vocab_size, cfg.n_embd)               # token embeddings (input)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.apply(self._init)

    def _init(self, m):
        # As in seedling-124m-gpt2: N(0, 0.02) for the linear layers and the embedding. The one layer per block that
        # writes into the residual stream (out_proj) is scaled by 1/sqrt(n_layer), as in Mamba (one residual branch
        # per layer, where GPT-2 has two). The convolution keeps PyTorch's default initialisation, as in Mamba.
        if isinstance(m, nn.Linear):
            std = 0.02 / math.sqrt(self.cfg.n_layer) if getattr(m, "residual", False) else 0.02
            nn.init.normal_(m.weight, 0.0, std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None, return_weights=False):
        X = self.drop(self.E(idx))                  # no position embeddings: order enters through the recurrence
        all_weights = []
        for block in self.blocks:
            X, w = block(X, return_weights)
            all_weights.append(w)
        Y_f = self.ln_f(X)
        logits = Y_f @ self.E.weight.T          # weight tying: the output layer reuses E
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        if return_weights:
            return logits, loss, all_weights
        return logits, loss

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.E.weight.numel()
