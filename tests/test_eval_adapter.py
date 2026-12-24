# The existing lm-evaluation-harness adapter (../eval/seedling_lm.py, unchanged) loads new checkpoints from
# every architecture's suite-dev code, primary (float32) and dense (bfloat16), and scores a continuation.
# Uses the eval folder's own environment (../eval/.venv); skipped if it is not there. Nothing is written
# into ../eval (no results, no bytecode).

import os
import subprocess
import sys

import pytest

from conftest import ARCHS, ORIGINAL, SUITE, train

VENV = ORIGINAL / "eval" / ".venv" / "bin" / "python"

SCRIPT = r"""
import sys, math
sys.path.insert(0, sys.argv[1])
from seedling_lm import SeedlingLM
class R:
    def __init__(self, *args): self.args = args
lm = SeedlingLM(code_dir=sys.argv[2], checkpoint=sys.argv[3], data_dir=sys.argv[4], device="cpu", batch_size=2)
ll = lm.loglikelihood([R("The sky is", " blue"), R("Two plus two is", " four")])
roll = lm.loglikelihood_rolling([R("The psychologist gave the candidate a test.")])
assert len(ll) == 2 and all(math.isfinite(x[0]) for x in ll), ll
assert math.isfinite(roll[0]), roll
print("ok", ll, roll)
"""


@pytest.mark.parametrize("arch", ARCHS)
def test_adapter_scores_new_checkpoints(arch, smoke_data, tmp_path):
    if not VENV.exists():
        pytest.skip("../eval/.venv not on this machine")
    train(arch, smoke_data, tmp_path / "run", "--schedule", "dense", "--dense-dtype", "bfloat16")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4"}
    for ckpt in ("step_000001_0M_tokens.pt", "step_000040_0M_tokens.pt"):
        r = subprocess.run([str(VENV), "-c", SCRIPT, str(ORIGINAL / "eval"), str(SUITE / arch / "code"),
                            str(tmp_path / "run" / "kept" / ckpt), str(smoke_data)],
                           capture_output=True, text=True, env=env, cwd=tmp_path)
        assert r.returncode == 0 and "ok" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
