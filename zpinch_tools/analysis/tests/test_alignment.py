#!/usr/bin/env python3
"""
§5.4 alignment check on real data: take a run's line_y series over its window, shift every record by a known phase
(a) constant alpha = 1.234 rad, (b) a different random phase per record, and redo the A6 streamer-frame average.
The aligned average (all four fields and dB_x, every k_y) must be unchanged to round-off; the lab-frame average must
change (sanity). Also checks that the aligned k_y = 1 coefficient of dB_x is -i |c_1| on every record.

    ~/flucs_work/.venv/bin/python tests/test_alignment.py [RUN ...]   (default: L04-B05-T1, K-P04B05-E1-T1, P04B09-T2-k8)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from zp_analysis import defs, io, stats  # noqa: E402

R = os.path.expanduser("~/flucs_work/runs")


def aligned_avg(L, ky):
    phi = defs.streamer_phase(defs.coeff_B(L, ky)[:, defs.kidx(ky, 1)])
    La = defs.shift_coeffs(L, ky, defs.align_shift(phi))
    return np.concatenate([La, defs.coeff_B(La, ky)[:, None, :]], axis=1)


def main():
    runs = sys.argv[1:] or [f"{R}/subcrit_pilot/L04-B05-T1", f"{R}/subcrit_pilot/K-P04B05-E1-T1", f"{R}/prod4/P04B09-T2-k8"]
    nfail = 0
    for run in runs:
        cfg = io.read_point(run)
        segs, _ = io.select_segments(run)
        dims = io.read_toml_dims(segs[0]["dir"])
        r1, _ = io.read_1d(segs, int(cfg["nx"]), int(cfg["ny"]), dims["Lx"], dims["Ly"])
        t, ky, L = r1["t1"], r1["ky"], r1["line_y"]
        w = stats.window_subcrit(cfg) or (100.0, t[-1])
        m = (t >= w[0] - 1e-9) & (t <= w[1] + 1e-9)
        L = L[m]
        A0 = aligned_avg(L, ky)
        scale = np.max(np.abs(A0.mean(axis=0)))
        rng = np.random.default_rng(1)
        k1 = A0[:, 4, defs.kidx(ky, 1)]
        d1 = float(np.max(np.abs(k1 - (-1j * np.abs(k1)))) / np.max(np.abs(k1)))
        res = [("aligned c_1(B) = -i|c_1| on every record (max rel)", d1, d1 < 1e-12)]
        for tag, delta in (("constant shift 1.234", np.full(len(L), 1.234)),
                           ("random shift per record", rng.uniform(-np.pi, np.pi, len(L)))):
            Ls = defs.shift_coeffs(L, ky, delta)
            A1 = aligned_avg(Ls, ky)
            d = float(np.max(np.abs(A1.mean(axis=0) - A0.mean(axis=0))) / scale)
            dl = float(np.max(np.abs(Ls.mean(axis=0) - L.mean(axis=0))) / scale)
            res.append((f"{tag}: aligned average change (max rel)", d, d < 1e-12))
            res.append((f"{tag}: lab-frame average change (must be > 0)", dl, dl > 1e-6))
        print(f"== {os.path.basename(run)}: window {w[0]:g}-{w[1]:g}, {len(L)} records")
        for name, val, ok in res:
            nfail += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  {name:58s} {val:.2e}")
    print(f"\nalignment tests: {nfail} FAIL")
    return nfail


if __name__ == "__main__":
    sys.exit(main())
