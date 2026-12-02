#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
#
# STAGE=smoke              GPU + info check only (default in kaggle-run.yml)
# STAGE=c1_smoke           whole C1 loop on Qwen2.5-0.5B-Instruct (minutes; also runs locally with ALLOW_NO_GPU=1)
# STAGE=c1_baseline_proxy  C1: DiffMean/LAPE sweep + gated/orthogonal variants + proxy scoring (hours)
# Optional env: CLAS_MODEL, CLAS_JUDGE (override model ids or local /kaggle/input/... paths),
#               HF_TOKEN (or a Kaggle secret named HF_TOKEN) for gated models.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
cd "$(dirname "$0")"
mkdir -p "$OUT" "$WORK"

if [ "${ALLOW_NO_GPU:-0}" != "1" ]; then
  nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }
fi

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ZIPDIR="$WORK"
    ;;
  c1_smoke|c1_baseline_proxy)
    pip install -q -r requirements.txt
    export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
    SDIR="$WORK/$STAGE"; ZIPDIR="$SDIR/out"
    mkdir -p "$ZIPDIR"
    EXTRA=()
    [ -n "${CLAS_MODEL:-}" ] && EXTRA+=(--set "model=${CLAS_MODEL}")
    [ -n "${CLAS_JUDGE:-}" ] && EXTRA+=(--set "judge_model=${CLAS_JUDGE}")
    GPUFLAG=(--require-gpu); [ "${ALLOW_NO_GPU:-0}" = "1" ] && GPUFLAG=()
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$ZIPDIR/info.txt"
    set +e
    python -m clas_steer.stages "$STAGE" --config "configs/$STAGE.yaml" --out "$ZIPDIR" --work "$SDIR" \
      ${GPUFLAG[@]+"${GPUFLAG[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$ZIPDIR/stage.log"
    RC=${PIPESTATUS[0]}
    set -e
    if [ "$RC" -ne 0 ]; then
      # keep partial artefacts for debugging, still exactly one zip, and fail the session
      ( cd "$ZIPDIR" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . )
      echo "stage $STAGE failed rc=$RC" >&2; exit "$RC"
    fi
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

( cd "$ZIPDIR" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . )
ls -l "$OUT"
