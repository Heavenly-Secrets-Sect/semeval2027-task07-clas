#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
#
# STAGE=smoke              GPU + info check only (default in kaggle-run.yml)
# STAGE=c1_smoke           whole C1 loop on Qwen2.5-0.5B-Instruct (minutes)
# STAGE=c1_baseline_proxy  C1: DiffMean/LAPE sweep + gated/orthogonal variants + proxy scoring (hours)
# STAGE=c2_night          C2: Fox-style decision-step steering ablation; session 1 = base+heads+steps, 2 = base+gate+all3
# Optional env: BUDGET_HOURS (stage stops starting arms near it; default from the yaml),
#                CLAS_MODEL, CLAS_JUDGE (override model ids or local /kaggle/input/... paths),
#               HF_TOKEN (or a Kaggle secret named HF_TOKEN) for gated models.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
cd "$(dirname "$0")"
mkdir -p "$OUT" "$WORK"
# keep everything the session prints, and on ANY failure leave a zip with it
exec > >(tee -a "$WORK/session.log") 2>&1
trap 'rc=$?; if [ $rc -ne 0 ] && ! ls "$OUT"/*.zip >/dev/null 2>&1; then ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . ) || true; fi' EXIT

if [ "${ALLOW_NO_GPU:-0}" != "1" ]; then
  nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }
fi

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ZIPDIR="$WORK"
    ;;
  c1_smoke|c1_baseline_proxy|c2_night)
    PIPLOG="$WORK/pip_install.log"
    if ! pip install -q -r requirements.txt >"$PIPLOG" 2>&1; then
      tail -n 40 "$PIPLOG" >&2
      ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" pip_install.log )
      echo "pip install of requirements.txt failed" >&2; exit 5
    fi
    # fasttext has no wheel for every Python version: try it separately and keep the log either way
    pip install -q fasttext-wheel >>"$PIPLOG" 2>&1 || pip install -q fasttext >>"$PIPLOG" 2>&1 \
      || echo "WARN: fasttext could not be installed (see pip_install.log)" >&2
    export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
    SDIR="$WORK/$STAGE"; ZIPDIR="$SDIR/out"
    mkdir -p "$ZIPDIR"
    EXTRA=()
    [ -n "${CLAS_MODEL:-}" ] && EXTRA+=(--set "model=${CLAS_MODEL}")
    [ -n "${CLAS_JUDGE:-}" ] && EXTRA+=(--set "judge_model=${CLAS_JUDGE}")
    GPUFLAG=(--require-gpu); [ "${ALLOW_NO_GPU:-0}" = "1" ] && GPUFLAG=()
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$ZIPDIR/info.txt"
    cp "$PIPLOG" "$ZIPDIR/pip_install.log" 2>/dev/null || true
    set +e
    python -m clas_steer.stages "$STAGE" --config "configs/$STAGE.yaml" --out "$ZIPDIR" --work "$SDIR" --session "$SESSION" \
      ${GPUFLAG[@]+"${GPUFLAG[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$ZIPDIR/stage.log"
    RC=${PIPESTATUS[0]}
    set -e
    if [ "$RC" -ne 0 ]; then
      # keep partial artefacts for debugging, still exactly one zip, and fail the session
      cp "$WORK/session.log" "$SDIR/session.log" 2>/dev/null || true
      ( cd "$SDIR" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . )   # whole stage dir: generations survive a failed judge pass
      echo "stage $STAGE failed rc=$RC" >&2; exit "$RC"
    fi
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

cp "$WORK/session.log" "$ZIPDIR/session.log" 2>/dev/null || true
( cd "$ZIPDIR" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . )
ls -l "$OUT"
