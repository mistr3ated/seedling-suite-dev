# seedling-326m-a124m-moe — convert a checkpoint to a Hugging Face Mixtral model
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# The model is a Mixtral (Jiang et al., 2024) in every respect that affects its outputs, so it is saved in the
# standard MixtralForCausalLM format and loads with AutoModelForCausalLM, and in tools built on it, with no
# custom code:
#     python convert_to_hf.py --checkpoint runs/small/best.pt --out hf/seedling-326m-a124m-moe
#     python convert_to_hf.py --checkpoint runs/small/kept/step_003815_1000M_tokens.pt --out hf/1B   # a kept copy
#
# Weights use Mixtral's original names (block_sparse_moe.experts.N.w1/w2/w3), which every version of
# transformers reads; transformers 5 regroups them into its stacked expert tensors when it loads them.
# The one real change is in the attention weights: Seedling rotates neighbouring pairs of dimensions with
# RoPE (x_2i, x_2i+1), while the Hugging Face code pairs dimension i with i + d_k/2. Reordering the rows of
# W_Q and W_K inside each head to (0, 2, 4, ..., 1, 3, 5, ...) makes the two identical; attention scores do
# not change, because queries and keys are reordered in the same way. --check compares the logits.

import argparse
import json
import os

import torch
from safetensors.torch import save_file

from config import ModelConfig
from forward_pass import Seedling
from tokenization import EOT, load_tokenizer


def rope_order(n_heads, d_k):
    """Row order that turns Seedling's (x_2i, x_2i+1) RoPE pairs into Hugging Face's (x_i, x_i+d_k/2) pairs."""
    within = torch.cat([torch.arange(0, d_k, 2), torch.arange(1, d_k, 2)])
    return torch.cat([h * d_k + within for h in range(n_heads)])


def hf_state_dict(model):
    cfg = model.cfg
    d_k = cfg.n_embd // cfg.n_head
    q_order, kv_order = rope_order(cfg.n_head, d_k), rope_order(cfg.n_kv_head, d_k)
    sd = {"model.embed_tokens.weight": model.E.weight, "model.norm.weight": model.ln_f.g}
    for i, b in enumerate(model.blocks):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = b.ln1.g
        sd[p + "post_attention_layernorm.weight"] = b.ln2.g
        sd[p + "self_attn.q_proj.weight"] = b.attn.W_Q.weight[q_order]
        sd[p + "self_attn.k_proj.weight"] = b.attn.W_K.weight[kv_order]
        sd[p + "self_attn.v_proj.weight"] = b.attn.W_V.weight
        sd[p + "self_attn.o_proj.weight"] = b.attn.W_O.weight
        sd[p + "block_sparse_moe.gate.weight"] = b.moe.W_G.weight
        for e in range(cfg.n_expert):
            sd[p + f"block_sparse_moe.experts.{e}.w1.weight"] = b.moe.W1[e]
            sd[p + f"block_sparse_moe.experts.{e}.w2.weight"] = b.moe.W2[e]
            sd[p + f"block_sparse_moe.experts.{e}.w3.weight"] = b.moe.W3[e]
    # lm_head is tied to embed_tokens (tie_word_embeddings), so it is not stored
    return {k: v.detach().to(torch.float32).contiguous().clone() for k, v in sd.items()}


def hf_config(cfg, eot_id, dtype):
    return {
        "architectures": ["MixtralForCausalLM"], "model_type": "mixtral",
        "vocab_size": cfg.vocab_size, "hidden_size": cfg.n_embd, "intermediate_size": cfg.expert_hidden,
        "num_hidden_layers": cfg.n_layer, "num_attention_heads": cfg.n_head, "num_key_value_heads": cfg.n_kv_head,
        "head_dim": cfg.n_embd // cfg.n_head, "hidden_act": "silu", "max_position_embeddings": cfg.seq_len,
        "rms_norm_eps": cfg.norm_eps, "rope_theta": cfg.rope_base,
        "rope_parameters": {"rope_type": "default", "rope_theta": cfg.rope_base},
        "num_local_experts": cfg.n_expert, "num_experts_per_tok": cfg.top_k,
        "router_aux_loss_coef": 0.01, "router_jitter_noise": 0.0, "output_router_logits": False,
        "sliding_window": None, "attention_dropout": 0.0, "tie_word_embeddings": True,
        "bos_token_id": eot_id, "eos_token_id": eot_id, "pad_token_id": None,
        "initializer_range": 0.02, "use_cache": True, "torch_dtype": dtype,
    }


def save_tokenizer(data_dir, out):
    """The byte-level BPE tokenizer as tokenizer.json, with <|endoftext|> as the start, end and unknown token."""
    tok = load_tokenizer(data_dir)
    tok.save(os.path.join(out, "tokenizer.json"))
    json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": EOT, "eos_token": EOT, "unk_token": EOT,
               "model_max_length": ModelConfig.seq_len, "add_bos_token": False, "add_prefix_space": False,
               "clean_up_tokenization_spaces": False},
              open(os.path.join(out, "tokenizer_config.json"), "w"), indent=2)
    json.dump({"bos_token": EOT, "eos_token": EOT, "unk_token": EOT},
              open(os.path.join(out, "special_tokens_map.json"), "w"), indent=2)
    return tok.token_to_id(EOT)


def convert(checkpoint, out, data_dir="data"):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Seedling(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    os.makedirs(out, exist_ok=True)
    eot_id = save_tokenizer(data_dir, out)
    save_file(hf_state_dict(model), os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    json.dump(hf_config(model.cfg, eot_id, "float32"), open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump({"bos_token_id": eot_id, "eos_token_id": eot_id, "do_sample": True, "temperature": 0.8, "top_p": 0.9},
              open(os.path.join(out, "generation_config.json"), "w"), indent=2)
    return model.eval()


@torch.no_grad()
def check(model, out, n=4, T=256):
    """Seedling and the converted model give the same logits on random tokens, and the same greedy text."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    x = torch.randint(0, 50_000, (n, T), generator=torch.Generator().manual_seed(1974))
    ours, _ = model(x)
    theirs = hf(x).logits
    diff = (ours - theirs).abs().max().item()
    print(f"max logit difference {diff:.2e} (largest logit {ours.abs().max().item():.2f})")
    tok = AutoTokenizer.from_pretrained(out)
    ids = tok("The sky is", return_tensors="pt").input_ids
    hf_text = tok.decode(hf.generate(ids, max_new_tokens=15, do_sample=False)[0])
    seq = ids
    for _ in range(15):
        seq = torch.cat([seq, model(seq)[0][:, -1:].argmax(-1)], dim=1)
    print("transformers:", repr(hf_text))
    print("Seedling:    ", repr(tok.decode(seq[0])))
    return diff


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="runs/small/best.pt")
    p.add_argument("--out", default="hf/seedling-326m-a124m-moe")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--check", action="store_true", help="load the result with transformers and compare the logits")
    args = p.parse_args()
    model = convert(args.checkpoint, args.out, args.data_dir)
    print(f"saved {args.out}")
    if args.check:
        check(model, args.out)
