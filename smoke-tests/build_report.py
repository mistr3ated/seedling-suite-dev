# Seedling suite (development) — readiness report from the GPU checks
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     python smoke-tests/build_report.py smoke-tests/2026-12-20        # from suite-dev/; writes smoke-tests/README.md
#
# Reads every <protocol>.json written by gpu_check.py under the folder (one subfolder per GPU) and the Mac test
# results in tests/, and writes a plain-language report of how ready each protocol is for its full run.

import datetime
import json
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
ORDER = ("gpt2", "llama", "llama-deep", "moe", "mamba")


def verdict(r):
    """Ready / Not ready, and the reasons."""
    c, problems = r["checks"], []
    m = c.get("main", {})
    if m.get("oom"):
        return "Not ready", [
            f"out of memory on {r['environment']['gpu']} at micro-batch {r['micro_batch']}"
        ]
    if m.get("returncode") != 0:
        return "Not ready", ["training run failed (see logs)"]
    w = c.get("weights", {})
    if not w.get("repeat_identical"):
        problems.append("two builds from the same seed differ")
    if w.get("mamba_fast_kernel") is False:
        problems.append("Mamba fast kernel not in use")
    if r["kind"] == "legacy-reproduction":
        if w.get("archived_max_diff") not in (0, 0.0):
            problems.append(
                f"starting weights differ from the archived original (largest difference {w.get('archived_max_diff')})"
            )
        vo = m.get("vs_original", {})
        s1 = vo.get("step1") or [None, None]
        if None in s1 or abs(s1[0] - s1[1]) > 1e-3:
            problems.append(f"first-step loss differs from the original run ({s1[0]} vs {s1[1]})")
    elif r["size"] in ("124M", "small") and w.get("archived_max_diff") in (0, 0.0):
        problems.append("starting weights identical to seed 1974 (the seed is not taking effect)")
    if not m.get("all_finite"):
        problems.append("non-finite loss")
    if (
        m.get("loss_last10") is not None
        and m.get("loss_first10") is not None
        and m["loss_last10"] >= m["loss_first10"]
    ):
        problems.append("loss did not fall")
    if not m.get("kept_match_plan"):
        problems.append("kept copies not at the planned steps")
    if not m.get("kept_dtypes_ok"):
        problems.append("kept copies in the wrong precision")
    if not c.get("load", {}).get("ok"):
        problems.append("kept copy did not load in the existing loader")
    rs, rp = c.get("resume", {}), c.get("repeat", {})
    if not (rs.get("resumed") and rs.get("last_step") == 40 and rs.get("returncode") == [0, 0]):
        problems.append("resume failed")
    else:
        noise = max(rp.get("max_abs_diff_vs_main_1_40") or 0, 1e-3)
        if (rs.get("max_abs_diff_vs_repeat_21_40") or 0) > 5 * noise:
            problems.append(
                f"resumed run drifts more than run-to-run noise ({rs['max_abs_diff_vs_repeat_21_40']} vs {noise})"
            )
    return ("Ready" if not problems else "Not ready"), problems


def main(root):
    """Regenerate the December validation report from the complete evidence set."""
    manifest = {
        r["name"]: r for r in json.loads((SUITE / "protocols/manifest.json").read_text())["protocols"]
    }
    data = []
    for f in root.glob("*/seedling-*.json"):
        r = json.loads(f.read_text())
        r["id"] = f.stem
        r["gpu"] = f.parent.name.upper()
        spec = manifest[f.stem]
        status, errors = verdict(r)
        if status != "Ready":
            raise ValueError(f"{f}: {errors}")
        if r.get("protocol") != f.stem or any(
            r[k] != spec[k]
            for k in (
                "architecture",
                "kind",
                "folder",
                "seeds",
                "size",
                "params_total",
                "params_active",
                "micro_batch",
            )
        ):
            raise ValueError(f"Protocol mismatch in {f}")
        env = json.loads((f.parent / "environment.json").read_text())
        if not env["train_bin_matches_original"] or env != r["environment"]:
            raise ValueError(f"Environment mismatch in {f}")
        steps = 250 if r["kind"] == "legacy-reproduction" else 100
        if (
            r["checks"]["main"]["steps_run"] != steps
            or r["steps_checked"] != steps
            or r["checks"]["repeat"]["returncode"] != 0
        ):
            raise ValueError(f"Incomplete run in {f}")
        data.append(r)
    if sorted(r["id"] for r in data) != sorted(k for k, v in manifest.items() if v.get("smoke_result")):
        raise ValueError("Missing or duplicate protocol results")
    names = dict(zip(ORDER, ["GPT-2", "Llama", "Llama Deep", "MoE", "Mamba"]))
    data.sort(
        key=lambda r: (ORDER.index(r["architecture"]), r["params_active"], r["seeds"]["init_seed"])
    )
    old = [r for r in data if r["kind"] == "legacy-reproduction"]
    new = [r for r in data if r["kind"] != "legacy-reproduction"]
    counts = [
        sum(r["kind"] == k for r in data)
        for k in ("legacy-reproduction", "init-seed-replicate", "scaled")
    ]
    if counts != [5, 10, 15]:
        raise ValueError("Unexpected validation design")
    largest = max((r for r in data if r["architecture"] == "moe"), key=lambda r: r["params_total"])
    peak = largest["checks"]["main"]["peak_gpu_mib"] / 1024
    lines = [
        "# GPU smoke tests for scaling",
        "",
        "PSYCHOMETRICS.AI / " + datetime.date.fromisoformat(root.name).strftime("%d %B %Y").upper(),
        "",
    ]

    def heading(title):
        lines.extend(["## " + title, ""])

    def para(text):
        lines.extend([text, ""])

    def table(headers, rows):
        def row(values):
            return "| " + " | ".join(map(str, values)) + " |"

        lines.extend([row(headers), row(["---"] + ["---:"] * (len(headers) - 1))])
        lines.extend(row(values) for values in rows)
        lines.append("")

    para(
        "Thirty configurations were tested on GPUs. The five original models are already trained and serve as controls for the revised training code."
    )
    table(
        ["Purpose", "Passed"],
        [
            ["Original model reproduction checks", "5 / 5"],
            ["New starting seeds at 124M (2012 and 2015)", "10 / 10"],
            ["Larger models (350M, 760M and 1.3B)", "15 / 15"],
            ["Total", "30 / 30"],
        ],
    )
    para(
        f"Use the {largest['gpu']} for the largest MoE (4.2B total, 1.3B active). Its main test peaked at {peak:.0f} GiB, above the capacity of an 80 GB GPU."
    )
    heading("1. Five original model reproduction checks")
    para(
        "Each check reran the first 250 training steps with seed 1974. Starting weights and first-step losses matched the originals exactly; later losses differ slightly, as expected from GPU non-determinism."
    )
    rows = []
    for r in old:
        v = r["checks"]["main"]["vs_original"]
        if r["checks"]["weights"]["archived_max_diff"] != 0 or v["step1"][0] != v["step1"][1]:
            raise ValueError(r["id"])
        rows.append(
            [
                names[r["architecture"]],
                v["step1"][0],
                (v["first_step_diff_over_1e-4"] or 251) - 1,
                v["max_abs_diff"],
                *v["step250"],
                "Pass",
            ]
        )
    table(
        [
            "Model",
            "Step 1 (both)",
            "Initial match",
            "Max abs. diff",
            "Step 250 new",
            "Original",
            "Result",
        ],
        rows,
    )
    para(
        "Initial match counts consecutive steps from the start with an absolute loss difference of at most 0.0001. The maximum difference covers all 250 steps. No full reruns are budgeted for these models."
    )
    heading("2. Twenty-five new configurations")
    hours = sum(r["projected_full_run"]["hours"] for r in new)
    cost = sum(r["projected_full_run"]["cost_usd"] for r in new)
    para(
        f"Estimated total for these {len(new)} configurations is {hours:,.0f} GPU-hours and USD {cost:,.0f}. These projections use median throughput after the first 20 steps and the GPU rates below. Actual costs may vary. Each new configuration completed a 100-step main test."
    )
    para(
        "MoE sizes refer to active parameters. Model identifiers give both total and active sizes. Peak memory is measured during the main test."
    )

    def perf(r):
        m = r["checks"]["main"]
        return [r["id"], r["gpu"], f"{m['peak_gpu_mib']/1024:.1f}", f"{m['tokens_per_s_median']:,}"]

    for label, group in [
        ("Starting seed replicates", [r for r in new if r["kind"] == "init-seed-replicate"]),
        ("Larger models", [r for r in new if r["kind"] == "scaled"]),
    ]:
        heading(label + " (" + str(len(group)) + ")")
        table(
            ["Protocol", "GPU", "GiB", "Tokens/s", "Days", "USD", "Test"],
            [
                perf(r)
                + [r["projected_full_run"]["days"], f"{r['projected_full_run']['cost_usd']:,}", "Pass"]
                for r in group
            ],
        )
    heading("3. Validation method")
    para(
        "Each test used the original training token file, verified by fingerprint. Two builds with the same seed had to produce identical starting weights. The 124M seed replicates also had to differ from the original weights. Training loss had to stay finite and average less over the final ten steps than over the first ten."
    )
    para(
        "The checks verified checkpoint timing, token counts and precision. A saved checkpoint was loaded and used to generate text. Each configuration ran again for 40 steps, then separately for 20 steps followed by a restart to step 40."
    )
    para(
        "Repeat and resume columns show maximum absolute loss differences. Repeat compares the first 40 steps with the main run. Resume compares steps 21–40 with the uninterrupted repeat. The allowed resume difference was five times the larger of the repeat difference and 0.001."
    )
    para("Short tests cannot establish convergence, final model quality or psychometric findings.")
    heading("4. Detailed results")
    table(["Original control", "GPU", "GiB", "Tokens/s"], [perf(r) for r in old])
    for label, group in [("Original controls", old), ("New runs", new)]:
        heading(label + " — checkpoint and recovery checks")
        table(
            ["Identifier", "Weights", "Saves", "Load", "Repeat", "Resume"],
            [
                [
                    r["id"],
                    "Match",
                    len(r["checks"]["main"]["kept_steps"]),
                    "Pass",
                    r["checks"]["repeat"]["max_abs_diff_vs_main_1_40"],
                    r["checks"]["resume"]["max_abs_diff_vs_repeat_21_40"],
                ]
                for r in group
            ],
        )
    para(
        "Weights compares two builds with the same seed. Saves counts checkpoints verified during the main test. All scheduled checks passed."
    )
    heading("5. Test environments")
    table(
        ["GPU", "Python", "PyTorch", "CUDA", "USD/hour", "Token file"],
        [
            [a["gpu"], a["python"], a["torch"], a["cuda"], a["price_per_hour"], "Match"]
            for a in [json.loads(p.read_text()) for p in sorted(root.glob("*/environment.json"))]
        ],
    )
    cpu = (SUITE / "tests/results_2026-12-20.txt").read_text()
    if not all(t in cpu for t in ["190 passed, 4 deselected", "4 passed, 25 deselected", "51 passed"]):
        raise ValueError("Check CPU test results")
    para(
        "Local CPU tests covered seed handling, model sizes, checkpoint schedules, recovery and evaluation. The recorded test suite had 190 passes with four slow tests deselected. All four passed separately. The run-folder suite also passed all 51 tests after the folders were renamed."
    )
    para(
        f"The [A100]({root.name}/a100/), [H100]({root.name}/h100/) and [H200]({root.name}/h200/) folders contain the JSON results and environment records. Five logs per configuration are retained locally."
    )

    Path(__file__).with_name("README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
