#!/bin/bash
# seedling-350m-llama-deep-seed1974: see PROTOCOL.md. Run on the GPU machine:
#     RATE=<price per hour> DATA=<folder with train.bin, val.bin, tokenizer/> bash run.sh
# Add --resume to continue after an interruption.
set -euo pipefail
cd "$(dirname "$0")"
python -u training.py --size 350M --schedule dense --init-seed 1974 --data-seed 1974 --train-seed 1974 --sample-seed 1974 --data-dir "${DATA:-/root/data}" --out-dir /root/runs/seedling-350m-llama-deep-seed1974 --protocol seedling-350m-llama-deep-seed1974 --gpu-cost "${RATE:?set RATE to the hourly GPU price}" "$@"
