# Seedling suite — experimental manifest
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     python protocols/build_manifest.py        # from suite-dev/: writes protocols/manifest.json and MANIFEST.md
#
# Every protocol: architecture, size, parameters (counted on PyTorch's meta device), token budget, seeds and
# their roles, checkpoint plan, launch command, compute estimates, and validation status from
# protocols/validation.json and the saved GPU results. Estimates are theoretical unless marked measured.

import importlib
import json
import runpy
import sys
from pathlib import Path

import torch

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "common"))
from schedule import keep_plan      # noqa: E402
from seeding import SEED_ROLES      # noqa: E402

BOOK = "https://github.com/mistr3ated/ai-psychometrics/tree/main/part2-how-llms-learn/seedling"
ARCHS = ("gpt2", "llama", "llama-deep", "moe", "mamba")
LEGACY_SIZE = {"gpt2": "124M", "llama": "small", "llama-deep": "small", "moe": "small", "mamba": "small"}
LEGACY_NAME = {"gpt2": "seedling-124m-gpt2", "llama": "seedling-124m-llama", "llama-deep": "seedling-124m-llama-deep",
               "moe": "seedling-326m-a124m-moe", "mamba": "seedling-124m-mamba"}
# Original 124M training hours, total cost in USD and GPU type, used to estimate compute costs.
MEASURED_124M = {"gpt2": (29.6, 65.74, "A100 80GB"), "llama": (31.5, 70.03, "A100 80GB"),
                 "llama-deep": (40.9, 90.75, "A100 80GB"), "moe": (27.1, 122.0, "H100 SXM"),
                 "mamba": (38.09, 168.38, "H100 SXM")}
TPS = 262_144
NEW_SEEDS = (2012, 2015, 2026)
NOT_GPU_TESTED = (2026,)
MODULES = ("config", "forward_pass", "generation", "optimization", "tokenization", "training", "plots")


def load(arch):
    for name in MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(SUITE / arch / "code"))
    try:
        return importlib.import_module("config"), importlib.import_module("forward_pass")
    finally:
        sys.path.remove(str(SUITE / arch / "code"))


def counts(config, fp, size_name):
    kw = {k: v for k, v in config.SIZES[size_name].items() if k in config.ModelConfig.__dataclass_fields__}
    with torch.device("meta"):
        m = fp.Seedling(config.ModelConfig(**kw))
    total, _ = m.n_params()
    return total, (m.n_active_params() if hasattr(m, "n_active_params") else total)


def label(n):
    return f"{n / 1e9:.1f}b".replace(".0b", "b") if n >= 1e9 else f"{round(n / 1e6)}m"


def protocol_name(arch, size_name, total, active, init_seed):
    size = "124m" if size_name in ("124M", "small") else size_name.lower()
    if arch == "moe":
        base = f"seedling-{label(total)}-a{label(active)}-moe" if size != "124m" else "seedling-326m-a124m-moe"
    else:
        base = f"seedling-{size}-{arch}"
    return f"{base}-seed{init_seed}"


def protocol(arch, config, fp, size_name, init_seed, schedule, kind, validation):
    size = config.SIZES[size_name]
    total, active = counts(config, fp, size_name)
    max_tokens = size["tokens"]
    max_steps = int(max_tokens // TPS)
    keep = size.get("keep_at_tokens", config.TrainConfig.keep_at_tokens)
    plan = keep_plan(schedule, keep, max_steps, TPS, max_tokens)
    n_primary = sum(k == "primary" for k in plan.values())
    n_dense = len(plan) - n_primary
    dense_dtype = size.get("dense_dtype", "float32")
    hours_124, cost_124, gpu = MEASURED_124M[arch]
    _, active_124 = counts(config, fp, LEGACY_SIZE[arch])
    scale = (active / active_124) * (max_tokens / 20e9)
    name = protocol_name(arch, size_name, total, active, init_seed)
    if kind == "legacy-reproduction":
        name = LEGACY_NAME[arch] + "-legacy-reproduction"
    seeds = {"init_seed": init_seed, "data_seed": 1974, "train_seed": 1974, "sample_seed": 1974}
    seed_args = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in seeds.items())
    if kind in ("init-seed-replicate", "scaled"):
        folder = f"{arch}/{name}"
    else:
        folder = f"{arch}/code"             # the shared code reproduces the original run
    done = name in validation["completed_training"]
    if done and kind == "init-seed-replicate":   # trained: the run folder now lives in the book repository
        folder = f"{BOOK}/{arch}/{name}"
    training = (f"python -u training.py --size {size_name} --schedule {schedule} {seed_args} "
                f"--data-dir /root/data --out-dir /root/runs/{name} --protocol {name} --gpu-cost RATE")
    command = f"cd suite-dev/{folder} && " + ("RATE=<price per hour> bash run.sh" if not folder.endswith("/code") else training)
    if folder.startswith(BOOK):
        command = f"cd ai-psychometrics/part2-how-llms-learn/seedling/{arch}/{name} && RATE=<price per hour> bash run.sh"
    extra = validation.get("protocols", {}).get(name, {})
    return {
        "name": name, "kind": kind, "architecture": arch, "size": size_name,
        "params_total": total, "params_active": active, "params_trainable": total,
        "model_config": {k: v for k, v in size.items() if k in config.ModelConfig.__dataclass_fields__},
        "tokens": max_tokens, "steps": max_steps, "tokens_per_step": TPS,
        "peak_lr": size["lr"], "micro_batch": size["micro_batch"],
        "seeds": seeds, "schedule": schedule, "dense_dtype": dense_dtype if schedule == "dense" else None,
        "kept_primary": n_primary, "kept_dense": n_dense, "keep_steps": {str(s): k for s, k in plan.items()},
        "train_hours_estimate": round(hours_124 * scale, 1), "cost_usd_estimate": round(cost_124 * scale),
        "estimate_basis": f"theoretical: measured {LEGACY_NAME[arch]} run ({hours_124} h on {gpu}) scaled by "
                          f"active parameters x tokens",
        "folder": folder, "training_command": training, "launch": command,
        "full_training": "Completed" if done else "Planned",
        "checks": validation["default"][kind]["checks"], "requirements": extra.get("requirements", []),
    }


def add_smoke_results(rows, date):
    root = SUITE / "smoke-tests"
    verdict = runpy.run_path(str(root / "build_report.py"))["verdict"]
    for row in rows:
        files = list((root / date).glob(f"*/{row['name']}.json"))
        if not files and row["seeds"]["init_seed"] in NOT_GPU_TESTED:
            row["smoke_test"], row["smoke_result"] = "", None
            continue
        if len(files) != 1:
            raise ValueError(f"Expected one GPU result for {row['name']}")
        path = files[0]
        result = json.loads(path.read_text())
        fields = ("architecture", "size", "seeds", "kind", "micro_batch", "params_total", "params_active")
        if result.get("protocol") != row["name"] or any(
                result[k] != row[k] for k in fields):
            raise ValueError(f"GPU result does not match the protocol: {path}")
        passed = (verdict(result)[0] == "Ready" and result["environment"]["train_bin_matches_original"]
                  and result["checks"]["main"]["steps_run"] == result["steps_checked"]
                  and result["checks"]["repeat"]["returncode"] == 0)
        row["smoke_test"] = "Passed" if passed else "Failed"
        row["smoke_result"] = path.relative_to(SUITE).as_posix()


def main():
    validation = json.load(open(SUITE / "protocols" / "validation.json"))
    out = []
    for arch in ARCHS:
        config, fp = load(arch)
        out.append(protocol(arch, config, fp, LEGACY_SIZE[arch], 1974, "legacy", "legacy-reproduction", validation))
        for seed in NEW_SEEDS:
            out.append(protocol(arch, config, fp, LEGACY_SIZE[arch], seed, "dense", "init-seed-replicate", validation))
        for size_name in ("350M", "760M", "1.3B"):
            out.append(protocol(arch, config, fp, size_name, 1974, "dense", "scaled", validation))
    add_smoke_results(out, validation["smoke_test_date"])
    manifest = {"seed_roles": SEED_ROLES, "protocols": out}
    json.dump(manifest, open(SUITE / "protocols" / "manifest.json", "w"), indent=1)

    new = [r for r in out if r["full_training"] == "Planned"]
    passed = sum(r["smoke_test"] == "Passed" for r in out)
    tested = sum(r["smoke_result"] is not None for r in out)
    lines = ["# Seedling suite — experimental manifest", "",
             f"**{len(out) - len(new)} models have completed full training. {len(new)} additional runs are planned.** "
             f"{passed} of {tested} GPU-tested configurations passed [GPU smoke testing](smoke-tests/README.md).", "",
             "Completed refers to the original models trained with seed 1974 and the 124M starting-weight seeds 2012, 2015 "
             "and 2026, whose run folders are now in the book repository (ai-psychometrics). The reproduction checks "
             "repeated the first 250 training steps. Each smoke-test result links to its GPU record.", "",
             "Parameter counts and checkpoint plans come from the model code. Cost estimates "
             "scale from the original 124M runs. The smoke-test report gives separate projections based on GPU throughput.", "",
             "| Protocol | Smoke test | Full training | Kind | Params (total / active) | Tokens | Seeds (init / data) | "
             "Kept (primary + dense) | Cost est. |", "|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        p = f"{r['params_total'] / 1e6:,.1f}M" + (f" / {r['params_active'] / 1e6:,.1f}M"
                                                  if r["params_active"] != r["params_total"] else "")
        smoke = f"[{r['smoke_test']}]({r['smoke_result']})" if r["smoke_result"] else r["smoke_test"]
        lines.append(f"| [`{r['name']}`]({r['folder']}/) | {smoke} | "
                     f"{r['full_training']} | {r['kind']} | {p} | {r['tokens'] / 1e9:g}B | {r['seeds']['init_seed']} / "
                     f"{r['seeds']['data_seed']} | {r['kept_primary']} + {r['kept_dense']} | "
                     f"${r['cost_usd_estimate']:,} |")
    lines += ["", f"New protocols: {len(new)}. Estimated cost ${sum(r['cost_usd_estimate'] for r in new):,} (theoretical).", "",
              "## Seeds", ""] + [f"- `{k}`: {v}" for k, v in SEED_ROLES.items()]
    lines += ["", "## Supporting checks", ""]
    for kind, v in validation["default"].items():
        lines += [f"**{kind}**", ""] + [f"- {c}" for c in v["checks"]] + [""]
    lines += ["## GPU requirements", ""]
    for name, details in validation["protocols"].items():
        lines.append(f"- `{name}`: " + " ".join(details["requirements"]))
    (SUITE / "MANIFEST.md").write_text("\n".join(lines) + "\n")
    print(f"{len(out)} protocols written")


if __name__ == "__main__":
    main()
