"""Session harness: absolute deadline, job-duration ledger, heartbeat and kill-safe partial zips.

Lesson from Task 12 c2-r2: Kaggle kills a session at its hard limit (budget_hours + 0.5 h) and anything
zipped only at a normal exit is lost. Rules implemented here (hub brief, 2026-12-03):
  * HARD_STOP = SESSION_T0 + (BUDGET_HOURS - 1.25) h; SESSION_T0 is taken at the very top of run_kaggle.sh
    and exported, so model downloads and pip time count.
  * A job may START only if now + estimate * 1.3 <= HARD_STOP, where the estimate is the measured mean
    duration per unit of that job kind (failed jobs count too), or the configured prior before any
    measurement.
  * After every job the caller writes `<stage>_s<k>_partial.zip` atomically (temp name in the same dir,
    then os.replace). Results and logs only: no weights, no caches, no *.pt/*.bin/*.safetensors.
  * SIGTERM (from `timeout` in run_kaggle.sh) raises SessionTerminated so `finally` blocks still run.

Pure Python (no torch), so it is unit-tested locally in milliseconds. CLI used by run_kaggle.sh:
    python -m clas_steer.harness zip DEST SRC_DIR [SRC_DIR ...]
    python -m clas_steer.harness hardstop        # prints HARD_STOP (epoch seconds) from the env
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
import zipfile
from pathlib import Path

SAFETY = 1.3                    # estimate multiplier before starting a job
RESERVE_H = 1.25                # HARD_STOP = T0 + budget - RESERVE_H
EXCLUDE_EXT = (".pt", ".pth", ".bin", ".safetensors", ".gguf", ".ckpt", ".npy", ".npz", ".zip", ".tmp", ".lock")
EXCLUDE_DIRS = ("cache", "_models", "models", "hf", ".cache", "__pycache__", "huggingface")
MAX_FILE_MB = 25.0              # any single file above this is skipped (keeps the zip small)


class SessionTerminated(RuntimeError):
    pass


def hard_stop_from_env(env=None, now: float | None = None) -> float:
    env = os.environ if env is None else env
    t0 = float(env.get("SESSION_T0") or (now if now is not None else time.time()))
    if env.get("HARD_STOP"):
        return float(env["HARD_STOP"])
    budget_h = float(env.get("BUDGET_HOURS") or 9.0)
    return t0 + (budget_h - RESERVE_H) * 3600.0


def install_term_handler():
    def _h(signum, frame):  # noqa: ARG001
        raise SessionTerminated(f"signal {signum}: session deadline (timeout in run_kaggle.sh)")
    signal.signal(signal.SIGTERM, _h)


class Ledger:
    """Measured durations per job kind, persisted as JSON so a resumed stage keeps its priors.
    Duration is stored per unit (e.g. per item) so jobs of different sizes share one estimate."""

    def __init__(self, path: Path | None, priors: dict, hard_stop: float, t0: float, clock=time.time, log=print):
        self.path, self.priors, self.hard_stop, self.t0 = (Path(path) if path else None), dict(priors), hard_stop, t0
        self.clock, self.log = clock, log
        self.obs: dict = {}
        if self.path and self.path.exists():
            try:
                self.obs = json.loads(self.path.read_text())
            except Exception:  # noqa: BLE001
                self.obs = {}

    def per_unit(self, kind: str) -> float:
        xs = self.obs.get(kind)
        if xs:
            return sum(xs) / len(xs)
        if kind not in self.priors:
            raise KeyError(f"no prior for job kind {kind!r}")
        return float(self.priors[kind])

    def estimate(self, kind: str, units: float = 1.0, overhead: float = 0.0) -> float:
        return self.per_unit(kind) * units + overhead

    def remaining(self) -> float:
        return self.hard_stop - self.clock()

    def can_start(self, seconds: float) -> bool:
        return self.clock() + seconds * SAFETY <= self.hard_stop

    def record(self, kind: str, seconds: float, units: float = 1.0):
        self.obs.setdefault(kind, []).append(seconds / max(units, 1e-9))
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.obs))
            os.replace(tmp, self.path)

    def _hb(self, what: str):
        el, rem = self.clock() - self.t0, self.remaining()
        self.log(f"HEARTBEAT {what} | elapsed {el / 3600:.2f} h | to HARD_STOP {rem / 3600:.2f} h")

    def run(self, kind: str, name: str, fn, units: float = 1.0, overhead: float = 0.0, extra_s: float = 0.0):
        """Run fn() if it fits before HARD_STOP. Returns (ran: bool, result). The measured duration is
        recorded even when fn raises (failed jobs count, then the exception propagates).
        extra_s: seconds that must stay free after this job (e.g. judging what it produces)."""
        est = self.estimate(kind, units, overhead)
        if not self.can_start(est + extra_s):
            self.log(f"DEADLINE SKIP {kind}:{name}: est {est:.0f}s (+{extra_s:.0f}s reserved) x{SAFETY} "
                     f"> remaining {self.remaining():.0f}s")
            return False, None
        self._hb(f"START {kind}:{name} est {est:.0f}s")
        t = self.clock()
        try:
            res = fn()
        except SessionTerminated:
            raise
        except BaseException:
            self.record(kind, max(self.clock() - t - overhead, 0.0), units)
            self._hb(f"FAIL {kind}:{name} after {self.clock() - t:.0f}s")
            raise
        dur = self.clock() - t
        self.record(kind, max(dur - overhead, 0.0), units)
        self._hb(f"END {kind}:{name} {dur:.0f}s")
        return True, res


def _wanted(f: Path, rel: Path) -> bool:
    """f: the file on disk; rel: its path inside the zip (directory filters apply to rel only)."""
    if rel.suffix.lower() in EXCLUDE_EXT:
        return False
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    try:
        return f.stat().st_size <= MAX_FILE_MB * 1024 * 1024
    except OSError:
        return False


def write_zip(dest: Path, sources, keep_names=()) -> Path:
    """Atomic small results zip. sources: dirs or files; each is stored under its own basename.
    keep_names: basenames that bypass the extension filter (e.g. a small vectors file)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp"          # not *.zip: fetch-results must never take a half file
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for src in sources:
            src = Path(src)
            if not src.exists():
                continue
            if src.is_file():
                if _wanted(src, Path(src.name)) or src.name in keep_names:
                    z.write(src, src.name)
                continue
            for f in sorted(src.rglob("*")):
                if not f.is_file():
                    continue
                rel = f.relative_to(src.parent)
                if _wanted(f, rel) or (f.name in keep_names and f.stat().st_size <= 64 * 1024 * 1024):
                    z.write(f, str(rel))
    os.replace(tmp, dest)
    return dest


def partial_name(stage: str, session) -> str:
    return f"{stage}_s{session}_partial.zip"


def write_partial(out_dir: Path, stage: str, session, sources, keep_names=()) -> Path:
    return write_zip(Path(out_dir) / partial_name(stage, session), sources, keep_names)


def finalize(out_dir: Path, stage: str, session, sources, ok: bool, keep_names=()) -> Path:
    """Final `<stage>_s<k>.zip` (ok) or `<stage>_s<k>_FAILED.zip`, then remove the partial zip."""
    name = f"{stage}_s{session}.zip" if ok else f"{stage}_s{session}_FAILED.zip"
    z = write_zip(Path(out_dir) / name, sources, keep_names)
    p = Path(out_dir) / partial_name(stage, session)
    if p.exists():
        p.unlink()
    return z


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if not a:
        print(__doc__); return 2
    if a[0] == "zip" and len(a) >= 3:
        write_zip(Path(a[1]), [Path(x) for x in a[2:]],
                  keep_names=("vectors_small.pt", "rebuilt_vectors.safetensors", "bonus_vectors.safetensors"))
        return 0
    if a[0] == "hardstop":
        print(int(hard_stop_from_env()))
        return 0
    print(__doc__); return 2


if __name__ == "__main__":
    raise SystemExit(main())
