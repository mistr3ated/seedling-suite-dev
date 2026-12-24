# Seedling suite (development) — convert a kept copy to Hugging Face format and check it
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     python pod/convert.py <run folder> <checkpoint.pt> <out folder>
#
# Uses the run folder's own code (config.py, forward_pass.py, tokenization.py). GPT-2 and Llama map to
# GPT2LMHeadModel and LlamaForCausalLM, as in the released models; MoE and Mamba use the run folder's
# convert_to_hf.py. The converted model must give the same logits as the original (to 1e-3) and the same
# tokenization, or the conversion fails.

import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def load_folder(folder):
    sys.path.insert(0, str(Path(folder).resolve()))
    import config, forward_pass, tokenization   # noqa: E401  (the run folder's own modules)
    hf = None
    if (Path(folder) / "convert_to_hf.py").exists():
        import convert_to_hf as hf
    return config, forward_pass, tokenization, hf


def rope_order(n_heads, d_k):
    """Row order that turns Seedling's (x_2i, x_2i+1) RoPE pairs into Hugging Face's (x_i, x_i+d_k/2) pairs."""
    within = torch.cat([torch.arange(0, d_k, 2), torch.arange(1, d_k, 2)])
    return torch.cat([h * d_k + within for h in range(n_heads)])


def gpt2_weights(model, c):
    cfg = dict(model_type="gpt2", architectures=["GPT2LMHeadModel"], vocab_size=c.vocab_size, n_positions=c.seq_len,
               n_embd=c.n_embd, n_head=c.n_head, n_layer=c.n_layer, activation_function="gelu_new",
               attn_pdrop=0., embd_pdrop=0., resid_pdrop=0.)
    sd = {"transformer.wte.weight": model.E.weight, "transformer.wpe.weight": model.P.weight}
    for k in ("weight", "bias"):
        sd["transformer.ln_f." + k] = getattr(model.ln_f, k)
        for i, b in enumerate(model.blocks):
            p = f"transformer.h.{i}."
            for n, l in [("ln_1", b.ln1), ("ln_2", b.ln2), ("attn.c_proj", b.attn.W_O), ("mlp.c_fc", b.mlp.W1),
                         ("mlp.c_proj", b.mlp.W2)]:
                sd[p + n + "." + k] = getattr(l, k).T if k == "weight" and not n.startswith("ln") else getattr(l, k)
            x = torch.cat([getattr(l, k) for l in (b.attn.W_Q, b.attn.W_K, b.attn.W_V)])
            sd[p + "attn.c_attn." + k] = x.T if k == "weight" else x
    return cfg, sd


def llama_weights(model, c):
    cfg = dict(model_type="llama", architectures=["LlamaForCausalLM"], vocab_size=c.vocab_size, hidden_size=c.n_embd,
               intermediate_size=c.ffn_hidden, num_hidden_layers=c.n_layer, num_attention_heads=c.n_head,
               num_key_value_heads=c.n_kv_head, max_position_embeddings=c.seq_len, rms_norm_eps=c.norm_eps,
               rope_theta=c.rope_base, rope_parameters=dict(rope_type="default", rope_theta=c.rope_base))
    sd = {"model.embed_tokens.weight": model.E.weight, "model.norm.weight": model.ln_f.g}
    d_k = c.n_embd // c.n_head
    for i, b in enumerate(model.blocks):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = b.ln1.g
        sd[p + "post_attention_layernorm.weight"] = b.ln2.g
        for n, l in zip("qkvo", [b.attn.W_Q, b.attn.W_K, b.attn.W_V, b.attn.W_O]):
            w = l.weight
            if n in "qk":
                w = w[rope_order(c.n_head if n == "q" else c.n_kv_head, d_k)]
            sd[p + "self_attn." + n + "_proj.weight"] = w
        for n, l in zip(["gate", "down", "up"], [b.mlp.W1, b.mlp.W2, b.mlp.W3]):
            sd[p + "mlp." + n + "_proj.weight"] = l.weight
    return cfg, sd


def save_tokenizer(tokenization, folder, out, seq_len):
    tok = tokenization.load_tokenizer(str(Path(folder) / "data"))
    eot = tokenization.EOT
    tok.save(str(out / "tokenizer.json"))
    json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": eot, "eos_token": eot, "unk_token": eot,
               "model_max_length": seq_len, "add_bos_token": False, "add_prefix_space": False,
               "clean_up_tokenization_spaces": False}, open(out / "tokenizer_config.json", "w"), indent=2)
    json.dump({"bos_token": eot, "eos_token": eot, "unk_token": eot}, open(out / "special_tokens_map.json", "w"), indent=2)
    return tok, tok.token_to_id(eot)


def convert(folder, checkpoint, out):
    config, forward_pass, tokenization, hf = load_folder(folder)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    c = config.ModelConfig(**ck["model_config"])
    model = forward_pass.Seedling(c)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    model.eval()
    tok, eot = save_tokenizer(tokenization, folder, out, c.seq_len)
    if hf is not None:                                   # MoE, Mamba
        cfg, sd = hf.hf_config(c, eot, "float32"), hf.hf_state_dict(model)
    elif hasattr(model, "P"):                            # GPT-2 (learned positions)
        cfg, sd = gpt2_weights(model, c)
    else:                                                # Llama, Llama-deep
        cfg, sd = llama_weights(model, c)
    cfg.update(bos_token_id=eot, eos_token_id=eot, tie_word_embeddings=True)
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    json.dump(dict(bos_token_id=eot, eos_token_id=eot, do_sample=False), open(out / "generation_config.json", "w"))
    save_file({k: v.detach().to(torch.float32).contiguous().clone() for k, v in sd.items()}, str(out / "model.safetensors"),
              metadata={"format": "pt"})
    return model, tok, ck


@torch.inference_mode()
def check(model, tok, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(out)
    for s in ("The sky is", "I see myself as someone who", "2 + 3 =", "Café en España — 東京", "  x\n\t", "<|endoftext|>"):
        assert tok.encode(s).ids == hf_tok(s).input_ids, s
    hf, info = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32, output_loading_info=True)
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info.get(k), str(info)[:500]
    x = torch.randint(0, len(hf_tok), (2, 64), generator=torch.Generator().manual_seed(1974))
    a, b = model(x)[0], hf.eval()(x).logits
    diff = (a - b).abs().max().item()
    torch.testing.assert_close(a, b, atol=1e-3, rtol=0)
    return diff


if __name__ == "__main__":
    folder, checkpoint, out = sys.argv[1:4]
    model, tok, ck = convert(folder, checkpoint, out)
    print(f"step {ck['step']}: max logit difference {check(model, tok, out):.2e}")
