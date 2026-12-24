# seedling-326m-a124m-moe — the model (forward pass): seedling-124m-llama with a mixture of experts
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# The one change from seedling-124m-llama: each layer's SwiGLU feed-forward layer is replaced by a sparse mixture of
# experts (Shazeer et al., 2017; Fedus et al., 2022), laid out as in Mixtral (Jiang et al., 2024). Each layer has
# 8 SwiGLU experts of half the Llama width (1,216); a router sends each token to its 2 highest-scoring experts and
# adds their outputs, weighted by the router's probabilities renormalised over the two. Every token therefore passes
# through the same feed-forward size as in seedling-124m-llama (2 x 1,216 = 2,432), so the model has the same active
# parameters (124.8M) but 326.6M in total. Nothing else changes.
#
# seedling-124m-llama, for reference:
# seedling-124m-gpt2 (GPT-2 style) with the changes that make up the Llama 3 recipe (Touvron et al., 2023;
# Grattafiori et al., 2024), each written from its original paper:
#   - RMSNorm in place of LayerNorm (Zhang & Sennrich, 2019)
#   - rotary position embeddings (RoPE) on queries and keys, in place of learned position embeddings (Su et al., 2021)
#   - SwiGLU feed-forward layer in place of the GELU MLP (Shazeer, 2020)
#   - grouped-query attention: 12 query heads share 4 key/value heads (Ainslie et al., 2023)
#   - no bias terms
# Everything else is as in seedling-124m-gpt2: pre-normalisation, residual stream R = X + O, then R2 = R + U, a final
# normalisation before the logits, the output layer tied to the input embedding (as in Llama 3.2 1B and 3B),
# and the same 12 layers, 12 heads and 768 dimensions.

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


class MixtureOfExperts(nn.Module):
    """n_expert SwiGLU feed-forward layers (SiLU(X W1_e) * (X W3_e)) W2_e and a router W_G. For each token the
    router gives a probability for every expert, softmax(X W_G); the token goes to the top_k most probable
    experts, and their outputs are added with those probabilities renormalised to sum to 1. The expert weights
    are stored as one stacked tensor per matrix (expert first), each expert's slice laid out like nn.Linear."""

    def __init__(self, cfg):
        super().__init__()
        self.n_expert, self.top_k = cfg.n_expert, cfg.top_k
        E, C, H = cfg.n_expert, cfg.n_embd, cfg.expert_hidden
        self.W_G = nn.Linear(C, E, bias=False)                 # router
        self.W1 = nn.Parameter(torch.empty(E, H, C))           # gate
        self.W3 = nn.Parameter(torch.empty(E, H, C))           # value
        self.W2 = nn.Parameter(torch.empty(E, C, H))           # back to the residual stream
        nn.init.normal_(self.W1, 0.0, 0.02)
        nn.init.normal_(self.W3, 0.0, 0.02)
        nn.init.normal_(self.W2, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))   # writes into the residual stream
        self.drop = nn.Dropout(cfg.dropout)

    def experts(self, x, top_i, top_p):
        if x.is_cuda and torch.cuda.get_device_capability(x.device) == (9, 0) and hasattr(torch, "_grouped_mm"):
            return self.experts_grouped(x, top_i, top_p)
        return self.experts_padded(x, top_i, top_p)

    def experts_grouped(self, x, top_i, top_p):
        """On H100 GPUs: every (token, expert) pair, sorted by expert, multiplied in one grouped product per weight
        matrix (each expert's rows by its own weights). Same result as experts_padded, without padding.
        Each expert also gets one row of zeros, because the grouped product hangs when an expert has no tokens
        (torch 2.8); a zero row gives zero output and zero gradient, and its output is discarded."""
        E, k, N = self.n_expert, self.top_k, x.shape[0]
        flat = torch.cat([top_i.flatten(), torch.arange(E, device=x.device)])   # the last E entries are the zero rows
        order = flat.argsort(stable=True)
        token = torch.where(order < N * k, order // k, N)      # row N of x_pad is the zero row
        ends = torch.bincount(flat, minlength=E).cumsum(0).to(torch.int32)   # where each expert's rows end
        x_pad = torch.cat([x, x.new_zeros(1, x.shape[-1])])
        xs = x_pad[token].to(torch.bfloat16)
        W1, W3, W2 = (W.to(torch.bfloat16).transpose(1, 2) for W in (self.W1, self.W3, self.W2))
        h = F.silu(torch._grouped_mm(xs, W1, offs=ends)) * torch._grouped_mm(xs, W3, offs=ends)
        p = torch.cat([top_p.flatten(), top_p.new_zeros(E)])[order, None].to(torch.bfloat16)
        y = torch._grouped_mm(h, W2, offs=ends) * p
        out = torch.zeros((N + 1, x.shape[-1]), dtype=y.dtype, device=x.device).index_add_(0, token, y)
        return out[:N].type_as(x)

    def experts_padded(self, x, top_i, top_p):
        """Every (token, expert) pair, sorted by expert and placed in one padded block per expert, so all experts
        are multiplied at once (batched matrix products). No token is dropped: the block is as long as the
        busiest expert's list, and the padding rows are never read back."""
        E, k = self.n_expert, self.top_k
        flat = top_i.flatten()                                  # (tokens x top_k,)
        order = flat.argsort(stable=True)
        expert = flat[order]
        token = order // k                                      # which token each sorted pair belongs to
        counts = torch.bincount(flat, minlength=E)
        row = torch.arange(flat.numel(), device=x.device) - (counts.cumsum(0) - counts)[expert]
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        block = x.new_zeros(E, int(counts.max()), x.shape[-1], dtype=dtype)   # in bf16 when training in bf16
        block[expert, row] = x[token].to(dtype)
        h = F.silu(block @ self.W1.transpose(1, 2)) * (block @ self.W3.transpose(1, 2))
        y = (h @ self.W2.transpose(1, 2))[expert, row] * top_p.flatten()[order, None].to(h.dtype)
        return torch.zeros(x.shape, dtype=y.dtype, device=x.device).index_add_(0, token, y).type_as(x)

    def forward(self, x):
        B, T, C = x.shape
        h = x.reshape(-1, C)
        router_logits = self.W_G(h)                             # (tokens, n_expert)
        probs = router_logits.float().softmax(-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)
        top_p = top_p / top_p.sum(-1, keepdim=True)
        return self.drop(self.experts(h, top_i, top_p)).view(B, T, C), router_logits


def load_balancing_loss(router_logits, n_expert, top_k):
    """Auxiliary loss that keeps the experts evenly used (Fedus et al., 2022, eqs. 4-6, in the top-k form used by
    Mixtral): n_expert x sum over experts of (share of tokens sent to the expert) x (mean router probability for it).
    Computed for each layer and averaged, so a layer that sends most tokens to a few experts is penalised even when
    other layers favour different experts (pooling the layers first can hide this). It equals top_k when every layer's
    load is perfectly even."""
    losses = []
    for logits in router_logits:
        probs = logits.float().softmax(-1)                                    # (tokens, n_expert)
        chosen = F.one_hot(probs.topk(top_k, dim=-1).indices, n_expert).float()   # (tokens, top_k, n_expert)
        losses.append((chosen.mean(0) * probs.mean(0)).sum() * n_expert)
    return torch.stack(losses).mean()


class Block(nn.Module):
    """One transformer layer with pre-RMSNorm: R = X + O, then R2 = R + U."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.moe = MixtureOfExperts(cfg)

    def forward(self, X, return_weights=False):
        O, weights = self.attn(self.ln1(X), return_weights)
        R = X + O
        U, router_logits = self.moe(self.ln2(R))
        return R + U, weights, router_logits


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

    def forward(self, idx, targets=None, return_weights=False, return_aux=False):
        """Returns (logits, loss); the loss is the cross-entropy only. With return_aux, also the load-balancing
        loss (added to the training loss with weight aux_loss_coef) and each layer's share of tokens per expert."""
        X = self.drop(self.E(idx))                  # no position embeddings: position enters through RoPE
        all_weights, all_router = [], []
        for block in self.blocks:
            X, w, r = block(X, return_weights)
            all_weights.append(w)
            all_router.append(r)
        Y_f = self.ln_f(X)
        logits = Y_f @ self.E.weight.T          # weight tying: the output layer reuses E
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        if return_weights:
            return logits, loss, all_weights
        if return_aux:
            aux = load_balancing_loss(all_router, self.cfg.n_expert, self.cfg.top_k)
            with torch.no_grad():
                load = torch.stack([F.one_hot(r.float().topk(self.cfg.top_k, dim=-1).indices, self.cfg.n_expert)
                                    .float().sum(1).mean(0) / self.cfg.top_k for r in all_router])   # (layer, expert)
            return logits, loss, aux, load
        return logits, loss

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.E.weight.numel()

    def n_active_params(self):
        """Parameters used for each token: everything except the experts the router did not choose."""
        total, _ = self.n_params()
        per_expert = sum(b.moe.W1[0].numel() + b.moe.W3[0].numel() + b.moe.W2[0].numel() for b in self.blocks)
        return total - (self.cfg.n_expert - self.cfg.top_k) * per_expert
