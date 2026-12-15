#!/usr/bin/env python3
"""
A8 / stationarity.py tests on synthetic runs through the whole Stage A pipeline (task 2026-12-14 section 3).

    ~/flucs_work/.venv/bin/python tests/test_stationarity.py [WORKDIR]   (default ~/flucs_work/runs/analysis/_tests_a8)

Runs of 0..10000 R/vA (0d and 1d every 1.0; segments of 1000, so the last is t10000: 5-digit names are read, in
numeric order), subcritical, t_stat_min 300; series from stationarity.synth (AR(1) noise): B = 2|c_1| sin(y + phase)
with |c_1| = max_y dBx / 2, so max_y dBx and |c_1(B)|^2 follow the synthetic dBx series.
    P  plateau                  -> settled
    R  ramp to 3000, plateau    -> A8 window starts after the ramp (>= 2500), settled
    D  slow drift (Q +50 %, dBx +0.6 over the run) -> not settled, drift of max_y dBx fails
    F  two levels, few switches -> not settled, switches fail
    M  two levels, many switches -> switch test passes (>= 10)
Also: the module self-test (stationarity.selftest); A8 of the pipeline == stationarity.assess_subcrit on the series
read back (identical window and verdict).
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import synth  # noqa: E402
from zp_analysis import io, stage_a  # noqa: E402
from zp_analysis.env import mods, provenance_code  # noqa: E402

RES = []


def check(name, cond, info=""):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name:60s} {info}")


def build_run(root, rid, kind, seed):
    st = mods()["st"]
    s = st.synth(kind, T=10000.0, seed=seed)
    t = s["t"]                                   # 1.0 spacing
    q = np.interp(t, s["t0d"], s["q"])           # 0d on the 1d times (every 1.0)
    dbx = s["dbx"]
    phase = 0.2 + 0.001 * t
    cB = np.zeros((len(t), len(synth.KY)), complex)
    cB[:, 1] = 0.5 * dbx * np.exp(1j * (phase - np.pi / 2))      # B = 2|c1| cos(y + arg c1) = dbx sin(y + phase)
    Ly_ = synth.lines_from_B(cB)
    el = synth.e_line_formula(cB)
    en = dict(E=el + 20.0, Q_over_QMHD=q)
    sc = {k: np.full(len(t), 0.5) for k in ("Q_es_over_QMHD", "Q_em_over_QMHD", "E_kx0_frac", "E_ky0kz0_frac", "dt_min")}
    run = os.path.join(root, rid)
    synth.chain(run, t, t, en, sc, np.full(len(t), 0.01), Ly_, synth.line_x_const(len(t)), 1000.0)
    p = synth.point(rid, "subcrit", [300.0, 10000.0], ic=dict(type="continuation"))
    p["subcrit"] = dict(t_stat_min=300.0)
    json.dump(p, open(os.path.join(run, "point.json"), "w"))
    return run, dict(t0d=t, q=q, t=t, dbx=dbx, dbx1sq=(0.5 * dbx) ** 2)


def main():
    work = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/flucs_work/runs/analysis/_tests_a8"))
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    st = mods()["st"]
    print("== stationarity.selftest")
    check("stationarity.selftest", st.selftest())
    prov = provenance_code()
    out = {}
    for rid, kind, seed in (("P", "plateau", 21), ("R", "ramp", 22), ("D", "drift", 23), ("F", "two_few", 24),
                            ("M", "two_many", 25)):
        run, sr = build_run(os.path.join(work, "synthetic"), rid, kind, seed)
        opts = dict(outdir=os.path.join(work, "out", rid), prov=prov, analysis_git=prov["analysis_git"], date=io.now(),
                    command="test_stationarity", window=None, include_running=False, force=False, pdf=False)
        D = stage_a.compute(run, opts)
        N, P = stage_a.numbers(D)
        stage_a.write(run, D, N, P, opts)
        J = json.load(open(os.path.join(opts["outdir"], "numbers.json")))
        a8 = J["numbers"]["A8"]
        out[rid] = a8
        print(f"== {rid} ({kind}): A8 window {a8['window']}, {a8['verdict']}")
        if rid == "P":
            segs = io.seg_names(run)
            check("5-digit segment names in numeric order", segs[-2:] == ["t9000", "t10000"] and len(segs) == 10,
                  f"{segs[:2]} .. {segs[-2:]}")
            check("A1 t range reaches 10000", abs(J["A1"]["t_range_0d"][1] - 10000.0) < 1e-9, f"{J['A1']['t_range_0d']}")
            r = st.assess_subcrit(dict(t0d=D["t0"], q=D["Q"], t=D["t1"], dbx=D["dbx_max"], dbx1sq=D["dbx1sq"]), 300.0)
            check("pipeline A8 == assess_subcrit on the series read back", r["window"] == a8["window"] and
                  r["settled"] == a8["settled"] and r["failing"] == a8["failing"], f"{r['window']} {a8['window']}")
            check("max_y dBx read back = synthetic dBx (ny 128 grid)", float(np.max(np.abs(D["dbx_max"] - sr["dbx"]))) < 2e-3
                  * float(np.max(sr["dbx"])), f"{float(np.max(np.abs(D['dbx_max'] - sr['dbx']))):.2e}")
            check("P plateau: settled", a8["settled"], a8["verdict"])
            rd = open(os.path.join(opts["outdir"], "README.txt")).read()
            check("README carries the A8 line", "A8 stationarity" in rd and "settled" in rd)
            check("A2 CSVs carry the A8 window", "a8_window" in open(os.path.join(opts["outdir"], "figs",
                                                                                "A2_history_0d.csv")).readline())
        if rid == "R":
            check("R ramp: A8 window starts after the ramp (>= 2500)", a8["window"][0] >= 2500.0, f"{a8['window'][0]:.0f}")
            check("R ramp: settled after the ramp", a8["settled"], a8["verdict"])
        if rid == "D":
            check("D slow drift: not settled", not a8["settled"], a8["verdict"])
            check("D slow drift: max_y dBx drift test fails", "drift_dbx" in a8["failing"], str(a8["failing"]))
        if rid == "F":
            check("F two levels, few switches: switch test fails", "switches" in a8["failing"],
                  f"{a8['tests']['switches']}")
        if rid == "M":
            sw = a8["tests"]["switches"]
            check("M two levels, many switches: switch test passes", sw["ok"] and sw["switches"] >= 10, f"{sw}")
    n_ok = sum(RES)
    print(f"\nstationarity / A8 tests: {n_ok} PASS, {len(RES) - n_ok} FAIL")
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
