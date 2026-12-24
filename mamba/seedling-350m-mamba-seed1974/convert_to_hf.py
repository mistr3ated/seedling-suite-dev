"""Export Seedling Mamba-2 to Transformers and compare against native CPU inference."""
import argparse
import json
import os
import torch
from safetensors.torch import save_file
from config import ModelConfig
from forward_pass import Seedling
from tokenization import EOT, load_tokenizer


def hf_config(c, eot, dtype):
    return dict(model_type="mamba2", architectures=["Mamba2ForCausalLM"],
                hidden_size=c.n_embd, num_hidden_layers=c.n_layer, vocab_size=c.vocab_size,
                num_heads=c.n_embd*c.expand//c.headdim, head_dim=c.headdim, n_groups=1,
                state_size=c.d_state, expand=c.expand, conv_kernel=c.d_conv, chunk_size=c.chunk,
                layer_norm_epsilon=c.norm_eps, tie_word_embeddings=True, dtype=dtype,
                bos_token_id=eot, eos_token_id=eot, pad_token_id=eot)


def hf_state_dict(model):
    weights = {}
    for key, tensor in model.state_dict().items():
        name = key.replace("E.weight", "embeddings.weight").replace("blocks.", "layers.")
        name = name.replace(".ln.g", ".norm.weight").replace("ln_f.g", "norm_f.weight")
        name = name.replace(".conv.", ".conv1d.").replace(".norm.g", ".norm.weight")
        weights["backbone." + name] = tensor.contiguous()
    return weights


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
    hf_ids = hf.generate(ids, max_new_tokens=15, do_sample=False)[0]
    hf_text = tok.decode(hf_ids)
    seq = ids
    for _ in range(len(hf_ids) - ids.size(1)):
        seq = torch.cat([seq, model(seq)[0][:, -1:].argmax(-1)], dim=1)
    print("transformers:", repr(hf_text))
    print("Seedling:    ", repr(tok.decode(seq[0])))
    if not torch.equal(seq[0], hf_ids) or not diff < 0.002:
        raise ValueError("Conversion mismatch")
    return diff


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="runs/small/best.pt")
    p.add_argument("--out", default="hf/seedling-124m-mamba")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--check", action="store_true", help="load the result with transformers and compare the logits")
    args = p.parse_args()
    model = convert(args.checkpoint, args.out, args.data_dir)
    print(f"saved {args.out}")
    if args.check:
        check(model, args.out)
