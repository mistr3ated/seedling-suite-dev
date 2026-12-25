# Seedling suite (development) — checkpoint schedules
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# A copy of the model is kept at the first optimiser step whose cumulative tokens reach a target,
# step = ceil(tokens / tokens_per_step), as in the original training.py. Every architecture and size uses
# the same 262,144 tokens per step, so a given step is the same text for every model.
#
# Two kinds of kept copy:
#   primary  the original schedule (step 0, 10M, 30M, 100M, 300M, 1B, 3B, 7B, 10B, 15B tokens and the end)
#            plus, for larger sizes, the exact steps where the smaller sizes stop (7B, 15B, 20B).
#            Always saved in float32, so they compare exactly with the original suite.
#   dense    extra copies for developmental analysis: steps 1, 2, 4 ... 128 (the first 33M tokens), then
#            every 10M to 100M, every 25M to 500M, every 50M to 1B, every 250M to 3B and every 500M to the end. Weights only,
#            in the dtype set per size (float32 at 124M, bfloat16 from 350M up).
# At 124M this is 87 saves (79 + the 8 early steps), including all 11 of the original schedule.

import math

LEGACY_TOKENS = (1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 6_999_769_088, 1e10, 14_999_879_680)
SUITE_BUDGETS = (7e9, 15e9, 20e9, 26e9)       # token budgets of the sizes (350M, 760M, 124M, 1.3B)
EARLY_STEPS = (1, 2, 4, 8, 16, 32, 64, 128)


def step_for(tokens, tokens_per_step):
    """First step whose cumulative tokens reach `tokens` (the original keep rule)."""
    return 0 if tokens <= 0 else math.ceil(tokens / tokens_per_step)


def budget_steps(max_tokens, tokens_per_step):
    """Exact last steps of the suite's smaller budgets, as the original GPT-2 code adds them."""
    return {int(b // tokens_per_step) for b in SUITE_BUDGETS if b < max_tokens}


def legacy_steps(keep_tokens, max_steps, tokens_per_step, max_tokens):
    """The original rule: step 0, the step for each keep token count, the smaller sizes' last steps and
    the final step. A smaller size's last step is skipped when the keep list already has a copy one step
    away: seedling-124m-llama was kept at 7,000M and 15,000M tokens rounded up (steps 26,703 and 57,221),
    the other models at the exact budget steps (26,702 and 57,220)."""
    steps = {step_for(t, tokens_per_step) for t in keep_tokens}
    steps |= {b for b in budget_steps(max_tokens, tokens_per_step) if not {b - 1, b + 1} & steps}
    steps |= {0, max_steps}
    return {s for s in steps if s <= max_steps}


def dense_grid_tokens(max_tokens):
    m = 1_000_000
    grid = [k * m for k in range(10, 101, 10)]
    grid += [k * m for k in range(125, 501, 25)]
    grid += [k * m for k in range(550, 1001, 50)]
    grid += [k * m for k in range(1250, 3000, 250)]
    grid += [k * m for k in range(3000, int(max_tokens // m), 500)]
    # the budgets themselves are kept at their exact (rounded-down) steps as primary copies
    return [t for t in grid if t not in SUITE_BUDGETS and t < max_tokens]


def keep_plan(schedule, keep_tokens, max_steps, tokens_per_step, max_tokens):
    """{step: 'primary' | 'dense'} for schedule 'legacy' (original steps only) or 'dense'."""
    plan = {s: "primary" for s in legacy_steps(keep_tokens, max_steps, tokens_per_step, max_tokens)}
    if schedule == "legacy":
        return dict(sorted(plan.items()))
    if schedule != "dense":
        raise ValueError(f"unknown schedule {schedule!r}")
    for s in EARLY_STEPS:
        if s <= max_steps:
            plan.setdefault(s, "dense")
    for t in dense_grid_tokens(max_tokens):
        s = step_for(t, tokens_per_step)
        if s <= max_steps:
            plan.setdefault(s, "dense")
    return dict(sorted(plan.items()))
