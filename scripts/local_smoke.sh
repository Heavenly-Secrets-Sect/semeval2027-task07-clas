#!/usr/bin/env bash
# Local check without GPU: unit tests + the whole C1 loop on Qwen2.5-0.5B-Instruct (~3 min on a laptop CPU).
# Needs internet once (model, FLORES mirror, CLaS-Bench questions, fastText LID). Writes under ./local_out (git-ignored).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q tests
ALLOW_NO_GPU=1 STAGE=c1_smoke CI_OUTPUT_DIR="$PWD/local_out/zip" CI_WORK_DIR="$PWD/local_out/work" bash run_kaggle.sh 0
