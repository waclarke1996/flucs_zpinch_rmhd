#!/usr/bin/env python3
"""Section 3.5: L04-B01-T1, L04-B00-T1 (kappa_beta 0.05, 0.0354) in successive 2000-R/vA windows from t = 4000. Reads Stage A
run with --window w0,w1 --what runs --out SRC/<w0>_<w1> (zp_report.py, unchanged), one folder per window; copies each
numbers.json to OUT/windows/. Per window: A6 terraces, 2|c_1|, 2|c_3| of the time-averaged <B> (and the time means of 2|c_k|),
slope of <B> at its zero crossings relative to max|d_y <B>| (a flat region at B = 0 drives it towards the terrace threshold 0.1),
Q, max dBx. Figure fig_lowkb_profiles.png; table lowkb_windows.csv.
Usage: lowkb.py SRC"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rcommon import OUT
from zp_analysis import defs

RUNS = ["L04-B01-T1", "L04-B00-T1"]
WINS = [(a, a + 2000) for a in range(4000, 14000, 2000)]


def main(src):
    os.makedirs(f"{OUT}/windows", exist_ok=True)
    rows = ["run,w0,w1,Q,dbx_max,amp1_tavg,amp3_tavg,amp3_over_amp1,amp1_mean,amp3_mean,n_terraces,terraces,zero_slope_over_max,"
            "zero_slope_over_amp1,width_B_lt_0.5"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    cm = plt.get_cmap("viridis")
    for a, r in zip(ax, RUNS):
        for i, (w0, w1) in enumerate(WINS):
            d = f"{src}/{w0}_{w1}/subcrit_pilot/{r}"
            J = json.load(open(f"{d}/numbers.json"))
            assert J["window"] == [float(w0), float(w1)], J["window"]
            shutil.copy(f"{d}/numbers.json", f"{OUT}/windows/{r}_{w0}_{w1}.numbers.json")
            N = J["numbers"]
            c = N["A6_coeffs_B"]
            amp = np.hypot(c["a"], c["b"])
            with np.load(f"{d}/cache/stageA.npz") as z:
                cB, ky = z["avg_al"][4], z["ky"]
            y, p = defs.profile(cB, ky, 1024, 2 * np.pi)
            _, dp = defs.profile(cB, ky, 1024, 2 * np.pi, deriv=1)
            zs = [abs(x["slope"]) for x in N["A6_zero_crossings"]["value"]]
            dy = y[1] - y[0]
            ter = N["A6_terraces"]["value"]
            rows.append(f"{r},{w0},{w1},{N['Q_over_QMHD']['value']:.4f},{N['dbx_max']['value']:.4f},{amp[0]:.4f},{amp[2]:.4f},"
                        f"{amp[2] / amp[0]:.4f},{N['amp1_B']['value']:.4f},{N['amp3_B']['value']:.4f},{len(ter)},"
                        + " ".join(f"{x['value']:+.3f}({x['width']:.2f})" for x in ter)
                        + f",{min(zs) / np.abs(dp).max():.3f},{min(zs) / amp[0]:.3f},{(np.abs(p) < 0.5).sum() * dy / 2:.3f}")
            a.plot(y, p, color=cm(i / (len(WINS) - 1)), label=f"[{w0}, {w1}]")
        a.axhline(0, color="0.6", lw=0.8)
        a.set(title=r, xlabel="y (streamer frame)"); a.grid(alpha=0.3); a.legend(fontsize=8)
    ax[0].set_ylabel("<dB_x>(y), 2000-R/vA windows")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_lowkb_profiles.png", dpi=100); plt.close(fig)
    open(f"{OUT}/lowkb_windows.csv", "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main(sys.argv[1])
