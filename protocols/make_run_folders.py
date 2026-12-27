# Seedling suite (development) — one self-contained folder per run
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     python protocols/build_manifest.py && python protocols/make_run_folders.py      # from suite-dev/
#
# For every new protocol in protocols/manifest.json this writes a folder with its own full copy of that model's
# code, made from the model's shared code (gpt2/code/, llama/code/, ...):
#     <model>/seedling-124m-<model>-seed2012/, ...-seed2015/, ...-seed2026/   new starting-weight seeds at 124M
#     <model>/seedling-350m-<model>-seed1974/, -760m-, -1.3b-     the larger sizes (MoE names give total and active size)
# (<model>/code/ is the shared code they are made from.)
# Each folder runs on its own (copy it to a GPU machine and run run.sh). Its files are the shared files with
# three changes: seeding.py and schedule.py sit beside training.py instead of in ../common, and config.py's
# defaults are the protocol's starting-weight seed and the dense schedule. PROTOCOL.md describes the run.

import json
import shutil
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
COPY = ("forward_pass.py", "generation.py", "optimization.py", "tokenization.py", "plots.py", "requirements.txt",
        "convert_to_hf.py")
MARKER = ".made_by_make_run_folders"
COMMON_LINE = 'sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))\n'


def edit(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def make(r):
    arch, folder = r["architecture"], SUITE / r["folder"]
    src = SUITE / arch / "code"
    if folder.exists():
        assert (folder / MARKER).exists(), f"{folder} was not made by this script; not replacing it"
        shutil.rmtree(folder)
    (folder / "data" / "tokenizer").mkdir(parents=True)
    for name in COPY:
        if (src / name).exists():
            shutil.copy2(src / name, folder / name)
    for name in ("vocab.json", "merges.txt"):
        shutil.copy2(src / "data" / "tokenizer" / name, folder / "data" / "tokenizer" / name)
    for name in ("seeding.py", "schedule.py"):
        shutil.copy2(SUITE / "common" / name, folder / name)

    training = (src / "training.py").read_text()
    training = edit(training, COMMON_LINE, "# seeding.py and schedule.py are in this folder\n")
    (folder / "training.py").write_text(training)

    config = (src / "config.py").read_text()
    seed = r["seeds"]["init_seed"]
    config = edit(config, "    init_seed: int = 1974            # starting weights\n",
                  f"    init_seed: int = {seed}            # starting weights ({r['name']})\n")
    config = edit(config, '    schedule: str = "legacy"         # kept copies: "legacy" (the original 11) or "dense" (common/schedule.py)\n',
                  '    schedule: str = "dense"          # kept copies: "legacy" (the original 11) or "dense" (schedule.py)\n')
    (folder / "config.py").write_text(config)

    cmd = (r["training_command"].replace("--data-dir /root/data", '--data-dir "${DATA:-/root/data}"')
           .replace("--gpu-cost RATE", '--gpu-cost "${RATE:?set RATE to the hourly GPU price}"'))
    (folder / "run.sh").write_text(
        "#!/bin/bash\n"
        f"# {r['name']}: see PROTOCOL.md. Run on the GPU machine:\n"
        "#     RATE=<price per hour> DATA=<folder with train.bin, val.bin, tokenizer/> bash run.sh\n"
        "# Add --resume to continue after an interruption.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        f'{cmd} "$@"\n')
    (folder / "run.sh").chmod(0o755)

    write_protocol(r)
    (folder / MARKER).write_text("")


def write_protocol(r):
    arch, folder = r["architecture"], SUITE / r["folder"]
    total, active = r["params_total"], r["params_active"]
    params = f"{total:,}" + (f" total, {active:,} active per token" if active != total else "")
    (folder / "PROTOCOL.md").write_text("\n".join([
        f"# {r['name']}", "",
        f"- Kind: {r['kind']}",
        f"- Architecture: {arch}, size {r['size']}; model settings {json.dumps(r['model_config'])}",
        f"- Parameters: {params} (all trainable)",
        f"- Training: {r['tokens'] / 1e9:g}B tokens, {r['steps']:,} steps of {r['tokens_per_step']:,} tokens, "
        f"peak learning rate {r['peak_lr']}, micro-batch {r['micro_batch']} (memory only; does not change training)",
        f"- Seeds: init {r['seeds']['init_seed']}, data {r['seeds']['data_seed']}, train {r['seeds']['train_seed']}, "
        f"sample {r['seeds']['sample_seed']} (roles in seeding.py)",
        f"- Kept copies: {r['kept_primary']} primary (float32) + {r['kept_dense']} dense ({r['dense_dtype']}); "
        f"steps in {'../' * len(Path(r['folder']).parts)}protocols/manifest.json",
        f"- Estimates: {r['train_hours_estimate']:,} h, "
        f"${r['cost_usd_estimate']:,}. {r['estimate_basis']}.",
        *([f"- Smoke test: " + (f"[{r['smoke_test']}](../../{r['smoke_result']})" if r["smoke_result"] else r["smoke_test"])]
          if r["smoke_test"] else []),
        f"- Full training: **{r['full_training']}**", "",
        "Checks passed:", *[f"- {c}" for c in r["checks"]], "",
        *(["GPU requirements:", *[f"- {c}" for c in r["requirements"]], ""] if r["requirements"] else []),
        "Launch: `RATE=<price per hour> bash run.sh`", "",
        "Made by `protocols/make_run_folders.py` from `" + arch + "/code/`; regenerate rather than edit.", ""]))


def main():
    manifest = json.load(open(SUITE / "protocols" / "manifest.json"))
    made = [r for r in manifest["protocols"] if r["kind"] != "legacy-reproduction" and r["full_training"] != "Completed"]
    for r in made:
        make(r)
    print(f"{len(made)} run folders written")


if __name__ == "__main__":
    main()
