import json
import signal
import zipfile

import pytest

from clas_steer import harness as H


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_hard_stop_from_env():
    assert H.hard_stop_from_env({"SESSION_T0": "1000", "BUDGET_HOURS": "9"}) == 1000 + 7.75 * 3600
    assert H.hard_stop_from_env({"SESSION_T0": "1000", "HARD_STOP": "5000"}) == 5000
    assert H.hard_stop_from_env({}, now=0) == 7.75 * 3600          # default budget 9 h


def test_ledger_prior_then_measured_and_deadline(tmp_path):
    clk = Clock(0)
    led = H.Ledger(tmp_path / "ledger.json", {"gen": 1.0}, hard_stop=1000, t0=0, clock=clk, log=lambda *a: None)
    # prior 1 s/unit, 700 units x 1.3 = 910 <= 1000: starts
    def job():
        clk.t += 1400          # takes 2 s/unit in reality
    ran, _ = led.run("gen", "a", job, units=700)
    assert ran and led.per_unit("gen") == pytest.approx(2.0)
    # persisted for a resumed stage
    assert json.loads((tmp_path / "ledger.json").read_text())["gen"] == [pytest.approx(2.0)]
    led2 = H.Ledger(tmp_path / "ledger.json", {"gen": 1.0}, hard_stop=10_000, t0=0, clock=clk, log=lambda *a: None)
    assert led2.per_unit("gen") == pytest.approx(2.0)
    # now past the stop: nothing starts
    ran, _ = led.run("gen", "b", lambda: 1 / 0, units=1)
    assert not ran


def test_ledger_reserve_and_failed_jobs_count():
    clk = Clock(0)
    led = H.Ledger(None, {"gen": 1.0, "judge": 0.1}, hard_stop=100, t0=0, clock=clk, log=lambda *a: None)
    assert not led.run("gen", "x", lambda: None, units=50, extra_s=30)[0]   # (50+30) x 1.3 > 100
    assert led.run("gen", "y", lambda: None, units=50, extra_s=20)[0]       # 70 x 1.3 <= 100

    def boom():
        clk.t += 30
        raise ValueError("oom")
    with pytest.raises(ValueError):
        led.run("judge", "z", boom, units=10)
    assert led.obs["judge"] == [pytest.approx(3.0)]                        # the failed job's time is recorded


def test_partial_zip_atomic_filters_and_finalize(tmp_path):
    src = tmp_path / "out"
    (src / "cache").mkdir(parents=True)
    (src / "results.csv").write_text("a,b\n1,2\n")
    (src / "model.safetensors").write_bytes(b"x" * 10)
    (src / "cache" / "stats.json").write_text("{}")
    (src / "vectors_small.pt").write_bytes(b"v")
    dest = tmp_path / "zips"
    z = H.write_partial(dest, "c3_select", 2, [src, tmp_path / "missing"], keep_names=("vectors_small.pt",))
    assert z.name == "c3_select_s2_partial.zip"
    names = zipfile.ZipFile(z).namelist()
    assert "out/results.csv" in names and "out/vectors_small.pt" in names
    assert not any("safetensors" in n or "cache/" in n for n in names)
    assert not list(dest.glob(".*.tmp"))                                     # temp file renamed away
    f = H.finalize(dest, "c3_select", 2, [src], ok=False)
    assert f.name == "c3_select_s2_FAILED.zip" and not (dest / "c3_select_s2_partial.zip").exists()
    ok = H.finalize(dest, "c3_select", 2, [src], ok=True)
    assert ok.name == "c3_select_s2.zip"


def test_term_handler_raises():
    old = signal.getsignal(signal.SIGTERM)
    try:
        H.install_term_handler()
        with pytest.raises(H.SessionTerminated):
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, old)


def test_cli_zip(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    (d / "x.json").write_text("{}")
    assert H.main(["zip", str(tmp_path / "f.zip"), str(d)]) == 0
    assert zipfile.ZipFile(tmp_path / "f.zip").namelist() == ["res/x.json"]
