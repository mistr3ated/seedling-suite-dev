# seedling-124m-llama-deep — the model (forward pass): seedling-124m-llama's code in a deep, narrow shape
# (27 layers of 576 dimensions in place of 12 of 768; the shape is set in config.py)
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# seedling-124m-gpt2 (GPT-2 style) with the changes that make up the Llama 3 recipe (Touvron et al., 2023;
# Grattafiori et al., 2024), each written from its original paper:
#   - RMSNorm in place of LayerNorm (Zhang & Sennrich, 2019)
#   - rotary position embeddings (RoPE) on queries and keys, in place of learned position embeddings (Su et al., 2021)
#   - SwiGLU feed-forward layer in place of the GELU MLP (Shazeer, 2020)
#   - grouped-query attention: query heads share key/value heads, 3 to 1 (Ainslie et al., 2023)
#   - no bias terms
# Everything else is as in seedling-124m-gpt2: pre-normalisation, residual stream R = X + O, then R2 = R + U, a final
# normalisation before the logits, the output layer tied to the input embedding (as in Llama 3.2 1B and 3B),
# with heads of 64 dimensions.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * g: LayerNorm without subtracting the mean and without a shift."""

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.g


def rope_tables(d_k, seq_len, base):
    """Angles m * theta_i for position m and pair i, with theta_i = base^(-2i / d_k)."""
    theta = base ** (-torch.arange(0, d_k, 2, dtype=torch.float32) / d_k)
    angles = torch.outer(torch.arange(seq_len, dtype=torch.float32), theta)      # (T, d_k / 2)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    """Rotate each pair of dimensions (x_2i, x_2i+1) of every head vector by the angle for its position,
    so the dot product of a rotated query and key depends only on their distance apart."""
    T = x.shape[-2]
    c, s = cos[:T], sin[:T]
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2).type_as(x)


class Attention(nn.Module):
    """Causal self-attention with RoPE and grouped-query attention: Q = XW_Q for 12 heads, K = XW_K and
    V = XW_V for 4 heads, each key/value head shared by 3 query heads; softmax(QK^T / sqrt(d_k)) V with
    future positions masked, heads joined and multiplied by W_O."""

    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.n_kv_head = cfg.n_head, cfg.n_kv_head
        self.d_k = cfg.n_embd // cfg.n_head
        self.W_Q = nn.Linear(cfg.n_embd, cfg.n_head * self.d_k, bias=False)
        self.W_K = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.d_k, bias=False)
        self.W_V = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.d_k, bias=False)
        self.W_O = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.W_O.residual = True
        cos, sin = rope_tables(self.d_k, cfg.seq_len, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.dropout = cfg.dropout

    def split_heads(self, x, n):
        B, T, _ = x.shape
        return x.view(B, T, n, self.d_k).transpose(1, 2)    # (B, heads, T, d_k)

    def forward(self, x, return_weights=False):
        B, T, C = x.shape
        Q = rotate(self.split_heads(self.W_Q(x), self.n_head), self.cos, self.sin)
        K = rotate(self.split_heads(self.W_K(x), self.n_kv_head), self.cos, self.sin)
        V = self.split_heads(self.W_V(x), self.n_kv_head)
        group = self.n_head // self.n_kv_head                  # query heads per key/value head
        K, V = K.repeat_interleave(group, dim=1), V.repeat_interleave(group, dim=1)
        if return_weights:
            # Written out in full; used only for the attention figures
            scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
            future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
            Z = weights @ V
        else:
            weights = None
            Z = F.scaled_dot_product_attention(Q, K, V, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        Z = Z.transpose(1, 2).contiguous().view(B, T, C)
        return self.W_O(Z), weights


class SwiGLU(nn.Module):
    """Feed-forward layer (SiLU(X W1) * (X W3)) W2: a gated version of the MLP."""

    def __init__(self, cfg):
        super().__init__()
        self.W1 = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=False)    # gate
        self.W3 = nn.Linear(cfg.n_embd, cfg.ffn_hidden, bias=False)    # value
        self.W2 = nn.Linear(cfg.ffn_hidden, cfg.n_embd, bias=False)
        self.W2.residual = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.W2(F.silu(self.W1(x)) * self.W3(x)))


class Block(nn.Module):
    """One transformer layer with pre-RMSNorm: R = X + O, then R2 = R + U."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, X, return_weights=False):
        O, weights = self.attn(self.ln1(X), return_weights)
        R = X + O
        U = self.mlp(self.ln2(R))
        return R + U, weights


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
        # As in seedling-124m-gpt2: N(0, 0.02), with the two layers that write into the residual stream (W_O and W2)
        # scaled by 1/sqrt(2 x n_layer)
        if isinstance(m, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.cfg.n_layer) if getattr(m, "residual", False) else 0.02
            nn.init.normal_(m.weight, 0.0, std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None, return_weights=False):
        X = self.drop(self.E(idx))                  # no position embeddings: position enters through RoPE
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
