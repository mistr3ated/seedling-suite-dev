#!/bin/bash
# Seedling suite (development) — run one protocol on a Linux GPU machine, from setup to verified upload
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     git clone https://github.com/mistr3ated/seedling-suite-dev /root/suite-dev
#     PROTOCOL=seedling-124m-gpt2-seed2012 RATE=2.22 HF_TOKEN=<write token> \
#         nohup bash /root/suite-dev/pod/start.sh > /root/start.log 2>&1 &
#
# 1. installs the run folder's requirements (tokenizers < 1, transformers for the conversion check)
# 2. sets OMP_NUM_THREADS to the CPU quota (containers can report more CPUs than they may use)
# 3. downloads and checks the token stream (pod/get_data.py) into DATA (default /root/data)
# 4. Mamba only: the Triton SSD kernels (state-spaces/mamba v2.2.6, Apache-2.0) beside the code
# 5. trains with run.sh into OUT (default /workspace/runs/<protocol>); after an interruption it resumes
#    from latest.pt, up to 3 attempts
# 6. meanwhile pod/upload.py converts, uploads and verifies every kept copy, then deletes it from the pod
# 7. when training ends: best, latest.pt and the run files; then UPLOAD_DONE is written and, if
#    STOP_WHEN_DONE=1 (default) on a RunPod pod, the pod stops itself; elsewhere it does nothing more
set -euo pipefail
: "${PROTOCOL:?set PROTOCOL}" "${RATE:?set RATE to the hourly GPU price}" "${HF_TOKEN:?set HF_TOKEN}"
export HF_TOKEN
# an SSH session lacks the pod's own variables (RUNPOD_POD_ID, RUNPOD_API_KEY), needed to stop the pod
while IFS= read -r -d '' kv; do
    case "$kv" in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) name="${kv%%=*}"; [ -n "${!name:-}" ] || export "$kv";; esac
done < /proc/1/environ 2> /dev/null || true
SUITE="$(cd "$(dirname "$0")/.." && pwd)"
FOLDER="$(ls -d "$SUITE"/*/"$PROTOCOL")"
DATA="${DATA:-/root/data}"
OUT="${OUT:-/workspace/runs/$PROTOCOL}"
mkdir -p "$OUT/logs"
exec > >(tee -a "$OUT/logs/start.log") 2>&1            # the setup log goes up with the run files
export SUITE_COMMIT="$(git -C "$SUITE" rev-parse HEAD 2>/dev/null || true)"
say() { echo "$(date '+%F %T') $*"; }
# a failure before training starts has nothing to save: stop the pod so an idle GPU is not billed
# (REST API v2 with the pod's own key, as Runpod documents; runpodctl as a fallback)
stop_pod() { if [ "${STOP_WHEN_DONE:-1}" = 1 ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    say "stopping the pod"
    curl -sf -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
        -H "Content-Type: application/json" -d '{"action": "stop"}' > /dev/null \
        || runpodctl stop pod "$RUNPOD_POD_ID" || say "could not stop the pod; stop it from the console"; fi; }
trap 'say "setup failed"; stop_pod' ERR

say "protocol $PROTOCOL in $FOLDER, data $DATA, output $OUT"
pip_install() { pip install -q "$@" || pip install -q --break-system-packages "$@"; }
pip_install -r "$FOLDER/requirements.txt" "tokenizers<1" "transformers>=5.12,<6" safetensors hf_xet huggingface_hub

read -r quota period 2> /dev/null < /sys/fs/cgroup/cpu.max || quota=max
if [ "$quota" = "max" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then   # cgroup v1 hosts
    quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    [ "$quota" -gt 0 ] || quota=max
fi
if [ "$quota" != "max" ]; then export OMP_NUM_THREADS=$(( quota / period )); else export OMP_NUM_THREADS=$(nproc); fi
say "OMP_NUM_THREADS=$OMP_NUM_THREADS"

python -u "$SUITE/pod/get_data.py" "$DATA"
for f in vocab.json merges.txt; do cmp "$DATA/tokenizer/$f" "$FOLDER/data/tokenizer/$f"; done

if [[ "$PROTOCOL" == *mamba* ]] && [ ! -d "$FOLDER/mamba_ssm" ]; then
    python - "$FOLDER" <<'EOF'
import sys, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
d = snapshot_download("psychometrics-ai/seedling-124m-mamba-archive", allow_patterns=["code/mamba_ssm/*"])
shutil.copytree(Path(d) / "code" / "mamba_ssm", Path(sys.argv[1]) / "mamba_ssm")
EOF
    pip_install einops
    say "Mamba kernels in place"
fi

trap - ERR
OMP_NUM_THREADS=2 python -u "$SUITE/pod/upload.py" watch "$FOLDER" "$OUT" "$PROTOCOL" >> "$OUT/logs/upload.log" 2>&1 &
UPLOADER=$!

for attempt in 1 2 3; do
    resume=(); [ -f "$OUT/latest.pt" ] && resume=(--resume)
    say "training, attempt $attempt ${resume[*]}"
    if RATE="$RATE" DATA="$DATA" bash "$FOLDER/run.sh" --out-dir "$OUT" "${resume[@]}" >> "$OUT/logs/train.log" 2>&1; then
        touch "$OUT/TRAINING_DONE"; break
    fi
    say "training stopped with an error (see $OUT/logs/train.log)"
done
[ -f "$OUT/TRAINING_DONE" ] || { say "training failed 3 times; uploads of finished copies continue in the background"; exit 1; }

wait "$UPLOADER"
for attempt in 1 2 3 4 5 6; do
    python -u "$SUITE/pod/upload.py" finish "$FOLDER" "$OUT" "$PROTOCOL" >> "$OUT/logs/upload.log" 2>&1 && break
    say "final upload failed, retrying in 10 min"; sleep 600
done
[ -f "$OUT/UPLOAD_DONE" ] || { say "final upload failed 6 times; the pod is left running so nothing is lost"; exit 1; }
say "all uploads verified"
stop_pod
