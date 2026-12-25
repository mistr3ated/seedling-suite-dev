# Seedling suite (development) — GPU checks of the run folders
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# Run on a GPU machine from suite-dev/:
#     python smoke-tests/gpu_check.py --data /workspace/data --reference /root/reference --price 2.19 \
#         --out /root/smoke-tests/a100 gpt2/code gpt2/seedling-124m-gpt2-seed2012 ...
#
# For each folder (a run folder, or <model>/code for the reproduction of the original run):
#   1. starting weights: two builds from the protocol's seed are identical; at 124M they are compared with the
#      archived untrained model of the original run (identical for seed 1974, different for 2012 and 2015)
#   2. main run: the folder's own launch command (run.sh, or the protocol's command for <model>/code) for a
#      few hundred steps: memory, speed, finite falling loss, kept copies at the right steps and dtypes;
#      at 124M the training losses are compared step by step with the original run
#   3. a kept copy loads with generation.load_model and generates text
#   4. repeat run: the same command again for 40 steps (GPU noise between identical runs)
#   5. resume: 20 steps, stop, --resume to 40, compared with the repeat run
# --reference holds <model>_step_000000.pt and <model>_metrics.jsonl from the original runs (Hugging Face archives).
# Each folder's results go to <out>/<protocol>.json and its logs to <out>/logs/. Checkpoints are deleted after use.

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
FINGERPRINT = "80002429560:f1c524cd81419e70f80c9fab8b74684c"


def fingerprint(path, chunk=1 << 24):
    h = hashlib.md5()
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        f.seek(max(0, size - chunk))
        h.update(f.read(chunk))
    return f"{size}:{h.hexdigest()}"


class PeakMemory:
    """Largest GPU memory in use (nvidia-smi, MiB) while a run is going."""

    def __init__(self):
        self.peak, self._stop = 0, threading.Event()

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self.peak = max(self.peak, max(int(x) for x in out.split()))
            except Exception:
                pass
            time.sleep(1)

    def __enter__(self):
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def jsonl(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def run(cmd, cwd, log, env_extra=None):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **(env_extra or {})}
    t0 = time.time()
    with open(log, "w") as f, PeakMemory() as mem:
        p = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return {"returncode": p.returncode, "seconds": round(time.time() - t0, 1), "peak_gpu_mib": mem.peak,
            "oom": "out of memory" in Path(log).read_text().lower()}


def losses(out):
    return {r["step"]: r["train_loss"] for r in jsonl(Path(out) / "metrics.jsonl")}


def max_diff(a, b, steps):
    d = [abs(a[s] - b[s]) for s in steps if s in a and s in b]
    return round(max(d), 6) if d else None


def check_folder(folder, protocol, args, logs):
    arch, name = protocol["architecture"], protocol["name"]
    code = SUITE / folder
    is_124m = protocol["size"] in ("124M", "small")
    steps = args.steps_124m if protocol["kind"] == "legacy-reproduction" else args.steps   # long run only where compared with the original
    res = {"protocol": name, "folder": folder, "kind": protocol["kind"], "architecture": arch, "size": protocol["size"],
           "seeds": protocol["seeds"], "params_total": protocol["params_total"], "params_active": protocol["params_active"],
           "micro_batch": protocol["micro_batch"], "steps_checked": steps, "checks": {}}
    tmp = Path(args.work) / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    pyenv = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    # 1. starting weights (on the CPU, as in training)
    ref0 = Path(args.reference) / f"{arch}_step_000000.pt"
    probe = (
        "import sys, json, os, torch\n"
        "sys.path.insert(0, '.'); sys.path.insert(0, '../../common')\n"
        "import config, forward_pass\n"
        "from seeding import build_model, seed_globals\n"
        f"size = config.SIZES[{protocol['size']!r}]\n"
        "kw = {k: v for k, v in size.items() if k in config.ModelConfig.__dataclass_fields__}\n"
        "cfg = config.ModelConfig(**kw)\n"
        f"seed_globals(1974); a = build_model(forward_pass.Seedling, cfg, {protocol['seeds']['init_seed']}).state_dict()\n"
        f"seed_globals(5); b = build_model(forward_pass.Seedling, cfg, {protocol['seeds']['init_seed']}).state_dict()\n"
        "out = {'repeat_identical': all(torch.equal(a[k], b[k]) for k in a),\n"
        "       'params': sum(v.numel() for v in a.values())}\n"
        "if hasattr(forward_pass, 'SSD_KERNEL'): out['mamba_fast_kernel'] = forward_pass.SSD_KERNEL is not None\n"
        f"ref = {str(ref0)!r}\n"
        f"if {is_124m} and os.path.exists(ref):\n"
        "    r = torch.load(ref, map_location='cpu', weights_only=False)['model']\n"
        "    out['archived_max_diff'] = max((a[k] - r[k]).abs().max().item() for k in a)\n"
        "print('RESULT ' + json.dumps(out))\n")
    p = subprocess.run([sys.executable, "-c", probe], cwd=code, capture_output=True, text=True, env=pyenv)
    (logs / f"{name}_weights.log").write_text(p.stdout + p.stderr)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    res["checks"]["weights"] = json.loads(line[0][7:]) if line else {"error": p.stderr[-2000:]}

    # launch command: run.sh in a run folder; the protocol's command in <model>/code
    if (code / "run.sh").exists():
        base = ["bash", "run.sh"]
    else:
        base = [sys.executable, "-u", "training.py"] + \
            protocol["training_command"].replace("--gpu-cost RATE", f"--gpu-cost {args.price}").split()[3:]
    env = {"RATE": str(args.price), "DATA": args.data}

    def launch(out, stop, eval_every, extra=()):
        return base + ["--data-dir", args.data, "--out-dir", str(out), "--stop-at-step", str(stop),
                       "--eval-every", str(eval_every), "--eval-batches", "10", "--gpu-cost", str(args.price),
                       *args.extra.split(), *extra]

    # 2. main run
    main = tmp / "main"
    r = run(launch(main, steps, steps), code, logs / f"{name}_main.log", env)
    m = jsonl(main / "metrics.jsonl")
    tps = [x["tokens_per_s"] for x in m if x["step"] > 20]
    loss = losses(main)
    r.update({"steps_run": len(m), "tokens_per_s_median": int(statistics.median(tps)) if tps else None,
              "loss_first10": round(sum(loss.get(s, 0) for s in range(1, 11)) / 10, 4) if len(loss) >= 10 else None,
              "loss_last10": round(sum(loss.get(s, 0) for s in range(steps - 9, steps + 1)) / 10, 4) if len(loss) >= steps else None,
              "all_finite": bool(loss) and all(math.isfinite(v) for v in loss.values())})
    run_json = json.load(open(main / "run.json")) if (main / "run.json").exists() else {}
    r["run_json_seeds"] = run_json.get("seeds")
    plan = sorted(int(s) for s in run_json.get("keep_plan", {}) if int(s) <= len(m))
    kept, dtypes_ok = {}, True
    if (main / "kept").exists():
        import torch
        for f in sorted((main / "kept").glob("step_*.pt")):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            dts = sorted({str(v.dtype) for v in ck["model"].values() if v.is_floating_point()})
            want = "torch.float32" if ck.get("kind") == "primary" or run_json.get("dense_dtype") == "float32" \
                else "torch.bfloat16"
            kept[ck["step"]] = {"kind": ck.get("kind"), "dtypes": dts}
            dtypes_ok &= dts == [want] and ck["tokens"] == ck["step"] * run_json["tokens_per_step"]
            del ck
    r["kept_steps"] = sorted(kept)
    r["kept_kinds"] = {s: v["kind"] for s, v in sorted(kept.items())}
    r["kept_match_plan"] = sorted(kept) == plan
    r["kept_dtypes_ok"] = dtypes_ok
    if is_124m:
        ref = {x["step"]: x["train_loss"] for x in jsonl(Path(args.reference) / f"{arch}_metrics.jsonl")}
        if ref:
            same = [s for s in range(1, steps + 1) if s in loss and s in ref]
            r["vs_original"] = {"max_abs_diff": max_diff(loss, ref, same),
                                "first_step_diff_over_1e-4": next((s for s in same if abs(loss[s] - ref[s]) > 1e-4), None),
                                "step1": [loss.get(1), ref.get(1)], f"step{steps}": [loss.get(steps), ref.get(steps)]}
    res["checks"]["main"] = r

    # 3. a kept copy loads with the existing loader and generates text
    if kept:
        step = max(s for s in kept if s <= 64) if any(s <= 64 for s in kept) else max(kept)
        f = next((main / "kept").glob(f"step_{step:06d}_*.pt"))
        probe = ("import sys, torch; sys.path.insert(0, '.')\n"
                 "import generation, tokenization\n"
                 f"m = generation.load_model({str(f)!r}, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))\n"
                 f"tok = tokenization.load_tokenizer({args.data!r})\n"
                 "print('RESULT', repr(generation.generate(m, tok, 'The sky is', max_new_tokens=8)))\n")
        p = subprocess.run([sys.executable, "-c", probe], cwd=code, capture_output=True, text=True, env=pyenv)
        res["checks"]["load"] = {"step": step, "kind": kept[step]["kind"], "ok": p.returncode == 0 and "RESULT" in p.stdout,
                                 "text": p.stdout.strip()[-200:], "error": p.stderr[-500:] if p.returncode else ""}
    shutil.rmtree(main, ignore_errors=True)

    if r["returncode"] == 0:
        # 4. repeat run, 5. resume
        rep, rdir = tmp / "repeat", tmp / "resume"
        r3 = run(launch(rep, 40, 20), code, logs / f"{name}_repeat.log", env)
        l3 = losses(rep)
        shutil.rmtree(rep, ignore_errors=True)
        r4a = run(launch(rdir, 20, 20), code, logs / f"{name}_resume_a.log", env)
        r4b = run(launch(rdir, 40, 20, ["--resume"]), code, logs / f"{name}_resume_b.log", env)
        l4 = losses(rdir)
        res["checks"]["repeat"] = {**r3, "max_abs_diff_vs_main_1_40": max_diff(l3, loss, range(1, 41)),
                                   "identical": all(l3[s] == loss[s] for s in range(1, 41) if s in l3 and s in loss)}
        res["checks"]["resume"] = {"returncode": [r4a["returncode"], r4b["returncode"]],
                                   "last_step": max(l4) if l4 else 0,
                                   "resumed": "resumed at step 20" in (logs / f"{name}_resume_b.log").read_text(),
                                   "max_abs_diff_vs_repeat_21_40": max_diff(l4, l3, range(21, 41)),
                                   "identical_21_40": all(l4.get(s) == l3.get(s) for s in range(21, 41))}
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", help="run folders, or <model>/code for the reproduction of the original run")
    p.add_argument("--data", required=True, help="folder with train.bin, val.bin and tokenizer/")
    p.add_argument("--reference", required=True, help="folder with <model>_step_000000.pt and <model>_metrics.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--work", default="/root/gpu-check-work", help="scratch space for checkpoints (deleted)")
    p.add_argument("--price", type=float, required=True, help="GPU price per hour, for the cost projection")
    p.add_argument("--steps-124m", type=int, default=250, help="steps for the reproductions of the original runs")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--extra", default="", help="extra training.py arguments (local dry runs only, e.g. '--size smoke --device cpu')")
    args = p.parse_args()

    manifest = {r["folder"]: r for r in json.load(open(SUITE / "protocols" / "manifest.json"))["protocols"]}
    out = Path(args.out)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    import torch
    cuda = torch.cuda.is_available()
    env = {"gpu": torch.cuda.get_device_name() if cuda else "cpu",
           "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9) if cuda else 0,
           "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version.split()[0],
           "price_per_hour": args.price, "train_bin": fingerprint(Path(args.data) / "train.bin")}
    env["train_bin_matches_original"] = env["train_bin"] == FINGERPRINT
    json.dump(env, open(out / "environment.json", "w"), indent=1)
    print(json.dumps(env), flush=True)
    for folder in args.folders:
        folder = folder.rstrip("/")
        t0 = time.time()
        res = check_folder(folder, manifest[folder], args, logs)
        res["environment"] = env
        res["check_minutes"] = round((time.time() - t0) / 60, 1)
        tps = res["checks"]["main"].get("tokens_per_s_median")
        if tps:
            hours = manifest[folder]["tokens"] / tps / 3600
            res["projected_full_run"] = {"hours": round(hours, 1), "days": round(hours / 24, 1),
                                         "cost_usd": round(hours * args.price), "gpu": env["gpu"]}
        json.dump(res, open(out / f"{res['protocol']}.json", "w"), indent=1)
        print(f"{folder}: done in {res['check_minutes']} min", flush=True)


if __name__ == "__main__":
    main()
