#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one final zip in $CI_OUTPUT_DIR, non-zero exit on failure,
# and a kill-safe partial zip (<stage>_s<k>_partial.zip) refreshed after every job.
SESSION_T0=$(date +%s)          # FIRST line of work: the deadline counts pip, downloads and everything else
export SESSION_T0
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
#
# STAGE=smoke              GPU + info check only
# STAGE=c1_smoke           whole C1 loop on Qwen2.5-0.5B-Instruct (minutes)
# STAGE=c1_baseline_proxy  C1: DiffMean/LAPE sweep + gated/orthogonal variants + proxy scoring (hours)
# STAGE=c2_night           C2: Fox-style decision-step steering ablation; session 1 = base+heads+steps, 2 = base+gate+all3
# STAGE=c3_select          C3 r1: s1 Llama-3.1-8B, s2 tiny-aya-global, s3 Qwen2.5-7B, s4 Mistral-7B selection; s5 judge agreement
# STAGE=c3_report          C3 r2: held-out report of the pinned configs (refuses to start while a pin is null);
#                          s1 Llama, s2 tiny-aya, s3 Qwen-7B, s4 Mistral-7B, s5 Llama noise rerun {none, dm_best, proposed}
# STAGE=c3_grid            C3 r1b: low-layer DiffMean grid + gate twins (s1-s6), fixed explanation-judge re-score (s7)
# STAGE=ff_smoke           FF r1: end-to-end check of the code submission in submission/ (s1 Llama, s2 tiny-aya): package
#                          layout check, unit tests by path, hook equivalence, longest inputs at 1024 tokens, vector rebuild,
#                          bonus pin selection, `submission/run.py` on every pair of T1/T2/T3/bonus, organisers' scorer
#                          (cloned at CLAS_ORG_SHA), uploads to the private HF repo (needs a write-scope HF_TOKEN)
# Env: BUDGET_HOURS (default 11.5 = kaggle-run.yml budget_hours; the bot's hard limit is budget + 0.5 h),
#      C3_SMOKE_ONLY=1 (c3-r0: access/hook/judge gate only), ALLOW_LLAMA_MIRROR=1 (owner policy: OFF by default;
#      enables the ungated unsloth Llama mirror as s1 fallback), CLAS_MODEL / CLAS_JUDGE (c1/c2 overrides),
#      HF_TOKEN (injected by the bot: manifest secrets) for the gated models; never printed.
#
# Harness (hub brief 2026-12-03, after Task 12 c2-r2 lost 16 GPU-h to a hard kill):
#   HARD_STOP = SESSION_T0 + (BUDGET_HOURS - 1.25) h. The python stage starts no job whose estimate x1.3 crosses it.
#   The stage itself runs under `timeout` until HARD_STOP + 30 min; SIGTERM -> the stage writes its partial zip and
#   exits; the EXIT trap then writes the final _FAILED.zip and removes the partial. A hard kill keeps the partial.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
BUDGET_HOURS="${BUDGET_HOURS:-11.5}"
export BUDGET_HOURS
export HF_HOME="${HF_HOME:-/kaggle/temp/hf}"    # HF caches outside $WORK (never zipped); /kaggle/temp has the disk
HARD_STOP=$(awk -v t="$SESSION_T0" -v b="$BUDGET_HOURS" 'BEGIN { printf "%d", t + (b - 1.25) * 3600 }')
export HARD_STOP
cd "$(dirname "$0")"
mkdir -p "$OUT" "$WORK"
export SESSION_LOG="$WORK/session.log"
# keep everything the session prints
exec > >(tee -a "$SESSION_LOG") 2>&1
echo "HEARTBEAT session start stage=$STAGE session=$SESSION budget=${BUDGET_HOURS}h hard_stop_in=$(( (HARD_STOP - SESSION_T0) / 60 )) min"

ZIPDIR="$WORK"                  # what the final zip contains (set per stage below)
SDIR="$WORK"
FINAL_DONE=0
zip_results() {                 # $1 = final zip name; results/logs only (python helper filters weights/caches)
  local name="$1"
  if [ -f "$PWD/src/clas_steer/harness.py" ] && command -v python >/dev/null 2>&1; then
    PYTHONPATH="$PWD/src:${PYTHONPATH:-}" python -m clas_steer.harness zip "$OUT/$name" "$ZIPDIR" \
      "$SDIR/gens" "$SDIR/scores" "$SDIR/heads" "$SESSION_LOG" && return 0
  fi
  ( cd "$ZIPDIR" && zip -qr "$OUT/.$name.tmp" . -x '*.pt' -x '*.safetensors' -x '*/_models/*' -x '*/cache/*' \
      && mv "$OUT/.$name.tmp" "$OUT/$name" ) || true
}
on_exit() {
  local rc=$?
  if [ "$FINAL_DONE" != "1" ]; then
    if [ "$rc" -eq 0 ]; then zip_results "${STAGE}_s${SESSION}.zip"; else zip_results "${STAGE}_s${SESSION}_FAILED.zip"; fi
    local final="$OUT/${STAGE}_s${SESSION}.zip"; [ "$rc" -eq 0 ] || final="$OUT/${STAGE}_s${SESSION}_FAILED.zip"
    if [ -f "$final" ]; then rm -f "$OUT/${STAGE}_s${SESSION}_partial.zip"; else echo "final zip missing: keeping the partial zip" >&2; fi
  fi
  echo "HEARTBEAT session end rc=$rc elapsed=$(( ($(date +%s) - SESSION_T0) / 60 )) min"
  ls -l "$OUT" 2>/dev/null || true
}
trap on_exit EXIT
trap 'echo "SIGTERM received: writing results zip"; exit 143' TERM

if [ "${ALLOW_NO_GPU:-0}" != "1" ]; then
  nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }
fi

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ZIPDIR="$WORK"
    ;;
  c1_smoke|c1_baseline_proxy|c2_night|c3_select|c3_report|c3_grid|ff_smoke)
    SDIR="$WORK/$STAGE"; ZIPDIR="$SDIR/out"
    mkdir -p "$ZIPDIR"
    PIPLOG="$ZIPDIR/pip_install.log"
    if ! pip install -q -r requirements.txt >"$PIPLOG" 2>&1; then
      tail -n 40 "$PIPLOG" >&2
      echo "pip install of requirements.txt failed" >&2; exit 5
    fi
    # fasttext: exactly what c3-r1b ran (fasttext 0.9.3; fasttext-wheel never builds on this image). The stage's smoke
    # gate FAILS if fastText LID cannot load (it is needed for every score)
    pip install -q fasttext==0.9.3 >>"$PIPLOG" 2>&1 || pip install -q fasttext-wheel >>"$PIPLOG" 2>&1 \
      || echo "WARN: fasttext could not be installed (see pip_install.log); the smoke gate will stop the session" >&2
    pip freeze > "$ZIPDIR/pip_freeze.txt" 2>/dev/null || true      # exact environment of this session, in the zip
    # hardening rule 2: every == pin must be what is installed (importlib.metadata), else stop before any download
    if ! python - <<'PYV' 2>&1 | tee "$ZIPDIR/env.txt"; then
import re, sys
from importlib.metadata import PackageNotFoundError, version
import torch
want = {}
for line in open("requirements.txt"):
    m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;#]+)", line)
    if m:
        want[m.group(1)] = m.group(2)
want["fasttext"] = "0.9.3"
have = {}
for k in want:
    try:
        have[k] = version(k)
    except PackageNotFoundError:
        have[k] = "MISSING"
print("torch", torch.__version__, have)
if torch.__version__ != "2.11.0+cu130":   # image-provided, not reinstalled: the in-session smoke covers every path
    print(f"WARNING: IMAGE TORCH CHANGED: {torch.__version__} (c3-r1b ran 2.11.0+cu130)")
bad = {k: (v, have[k]) for k, v in want.items() if have[k] != v and not (k == "bitsandbytes" and sys.platform != "linux")}
if bad:
    print("PINNED VERSION MISMATCH (wanted, installed):", bad)
    sys.exit(1)
PYV
      echo "environment check failed (see env.txt)" >&2; exit 5
    fi
    export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
    export CLAS_ZIP_DIR="$OUT"                       # partial zips land next to the final one
    if [ "$STAGE" = ff_smoke ]; then
      # organisers' scorer at a pinned commit (outside $WORK: never zipped); fail fast if it cannot be fetched
      export CLAS_ORG_DIR=/kaggle/temp/clas-org
      ORG_SHA=$(python -c "import yaml;print(yaml.safe_load(open('configs/ff_smoke.yaml'))['org_sha'])")
      if [ ! -f "$CLAS_ORG_DIR/evaluate.py" ]; then
        git clone -q https://github.com/d-gurgurov/CLaS-SemEval-2027 "$CLAS_ORG_DIR" \
          && git -C "$CLAS_ORG_DIR" checkout -q "$ORG_SHA" \
          || { echo "cannot fetch the organisers' scorer at $ORG_SHA" >&2; exit 4; }
      fi
      git -C "$CLAS_ORG_DIR" rev-parse HEAD > "$ZIPDIR/org_sha.txt"
      # steering vectors are learned artefacts and never in the public git repo: fetch them from the PRIVATE HF repo
      # (HF_TOKEN from the manifest secret, never printed) and verify sha256 against submission/vectors/vectors.lock.json
      if ! python -m clas_steer.ff_pack fetch-vectors > "$ZIPDIR/fetch_vectors.txt" 2>&1; then
        tail -n 5 "$ZIPDIR/fetch_vectors.txt" | grep -v -i token >&2; echo "cannot fetch the steering vectors from the private HF repo" >&2; exit 9
      fi
      tail -n 1 "$ZIPDIR/fetch_vectors.txt"
      # unit tests by file path (Kaggle ships a top-level `tests` package); CPU, seconds
      if ! python -m pytest -q -p no:cacheprovider "$PWD/tests/test_ff.py" > "$ZIPDIR/unit_tests.txt" 2>&1; then
        tail -n 30 "$ZIPDIR/unit_tests.txt" >&2; echo "unit tests failed" >&2; exit 4
      fi
      tail -n 1 "$ZIPDIR/unit_tests.txt"
    fi
    export CLAS_MODEL_DIR="${CLAS_MODEL_DIR:-/kaggle/temp/models}"   # gated snapshots: outside $WORK, never zipped
    EXTRA=()
    [ -n "${CLAS_MODEL:-}" ] && EXTRA+=(--set "model=${CLAS_MODEL}")
    [ -n "${CLAS_JUDGE:-}" ] && EXTRA+=(--set "judge_model=${CLAS_JUDGE}")
    GPUFLAG=(--require-gpu); [ "${ALLOW_NO_GPU:-0}" = "1" ] && GPUFLAG=()
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$ZIPDIR/info.txt"
    LEFT=$(( HARD_STOP + 1800 - $(date +%s) ))
    [ "$LEFT" -lt 600 ] && LEFT=600
    echo "HEARTBEAT stage start; timeout ${LEFT}s (HARD_STOP + 30 min)"
    set +e
    timeout --signal=TERM --kill-after=300 "$LEFT" \
      python -m clas_steer.stages "$STAGE" --config "configs/$STAGE.yaml" --out "$ZIPDIR" --work "$SDIR" --session "$SESSION" \
      ${GPUFLAG[@]+"${GPUFLAG[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$ZIPDIR/stage.log"
    RC=${PIPESTATUS[0]}
    set -e
    [ "$RC" -eq 124 ] && echo "STAGE TIMED OUT at HARD_STOP + 30 min (partial results kept)" >&2
    if [ "$RC" -ne 0 ]; then
      echo "stage $STAGE failed rc=$RC" >&2; exit "$RC"
    fi
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac
exit 0
