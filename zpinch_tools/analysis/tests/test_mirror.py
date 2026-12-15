#!/usr/bin/env python3
"""
Definitions mirrored from project code agree with it on real data (ANALYSIS.md "mirrors"):
  1. zp_analysis series (E at the 1d times, E_line, E_turb, max_y dBx, |dBx_ky1|^2, Q at the 0d times) ==
     campaign.subcrit_series(run, cfg), element by element, for every run given (default: all 14 subcrit_pilot runs and
     4 prod4 runs);
  2. stats.trend(t, ln y) == campaign.log_trend(t, y) (slope and bootstrap sigma) on those runs' E_turb and |dBx_ky1|^2.
Max relative difference reported per run; PASS if 0 (bit-identical) or < 1e-12.

    ~/flucs_work/.venv/bin/python tests/test_mirror.py [RUN ...]
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from zp_analysis import defs, io, stats  # noqa: E402
from zp_analysis.env import mods  # noqa: E402

R = os.path.expanduser("~/flucs_work/runs")


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return np.inf
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0


def main():
    runs = sys.argv[1:] or (sorted(glob.glob(f"{R}/subcrit_pilot/[KL]*-T?")) +
                            [f"{R}/prod4/{r}" for r in ("P04B09-T2-k8", "P09B10-T2-k8", "P10B00-T1-k8", "P07B11-T2-k8")])
    camp = mods()["campaign"]
    nfail = 0
    print(f"{'run':18s} {'E':>8s} {'E_line':>8s} {'E_turb':>8s} {'dbx':>8s} {'dbx1sq':>8s} {'q':>8s} "
          f"{'trend_E':>8s} {'trend_s':>8s}  (max relative difference)")
    for run in runs:
        cfg = io.read_point(run)
        sr = camp.subcrit_series(run, cfg)
        segs, notes = io.select_segments(run)
        r0, _ = io.read_0d(segs)
        dims = io.read_toml_dims(segs[0]["dir"])
        r1, _ = io.read_1d(segs, int(cfg["nx"]), int(cfg["ny"]), dims["Lx"], dims["Ly"])
        el = defs.e_line(r1["line_y"], r1["ky"], float(cfg["kb"]))
        e_at, et = defs.e_turb(r1["t1"], r0["t0"], r0["E0"], el)
        dmax, _ = defs.dbx_extrema(r1["dBx_y"])
        d = [rel(e_at, sr["E"]), rel(el, sr["E_line"]), rel(et, sr["E_turb"]), rel(dmax, sr["dbx"]),
             rel(defs.dbx1sq(r1["line_y"], r1["ky"]), sr["dbx1sq"]), rel(r0["Q"], sr["q"])]
        t = sr["t"]
        w = t >= max(min(camp.T_REF, t[-1]), t[-1] - camp.DECAYING_WIN) - 1e-9
        for y in (sr["E_turb"], sr["dbx1sq"]):
            a = camp.log_trend(t[w], y[w])
            b = stats.trend(t[w], np.log(np.maximum(y[w], 1e-300)))
            d.append(max(rel([b[0]], [a[0]]), rel([b[1]], [a[1]]) if np.isfinite(a[1]) else 0.0))
        ok = max(d) < 1e-12
        nfail += not ok
        print(f"{os.path.basename(run):18s} " + " ".join(f"{x:8.1e}" for x in d) + f"  {'PASS' if ok else 'FAIL'}")
    print(f"\nmirror tests: {len(runs) - nfail} PASS, {nfail} FAIL")
    return nfail


if __name__ == "__main__":
    sys.exit(main())
