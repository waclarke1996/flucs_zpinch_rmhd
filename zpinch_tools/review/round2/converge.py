#!/usr/bin/env python3
"""Section 3.6: K-P04B03-E1-T1 (kick) vs L04-B03-T1 (line), kappa_beta 0.1: Q/Q_MHD, max_y dBx, 2|c_1|, 2|c_3| of B in 2000-R/vA
windows (mean +- error, zp_analysis.stats), and the line run's outcome-window values. Figure fig_converge_kb01.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rcommon import OUT, SERIES, load, med50, mean_err, nums

K, L = "K-P04B03-E1-T1", "L04-B03-T1"
NM = ["Q/Q_MHD", "max_y dBx", "2|c1(B)|", "2|c3(B)|"]


def main():
    D = {r: load(r) for r in (K, L)}
    wL = nums(L)["window"]
    ref = {nm: mean_err(*SERIES[nm](D[L]), *wL) for nm in NM}
    print(f"L04-B03-T1 outcome window [{wL[0]:.0f}, {wL[1]:.0f}]: " + "; ".join(f"{nm} {v[0]:.4g} ± {v[1]:.2g}" for nm, v in ref.items()))
    rows = ["run,w0,w1," + ",".join(f"{n},{n}_err" for n in NM)]
    for w0 in range(0, 14000, 2000):
        s = []
        for r in (K, L):
            if D[r]["t1"][-1] < w0 + 1999:
                continue
            v = [mean_err(*SERIES[nm](D[r]), w0, w0 + 2000) for nm in NM]
            rows.append(f"{r},{w0},{w0 + 2000}," + ",".join(f"{m:.5g},{e:.2g}" for m, e in v))
            s.append(f"{r[:3]} " + "  ".join(f"{m:.4g}±{e:.1g}" for m, e in v))
        k = [mean_err(*SERIES[nm](D[K]), w0, w0 + 2000) for nm in NM]
        dev = "  K - L_ref: " + "  ".join(f"{(k[i][0] - ref[nm][0]) / np.hypot(k[i][1], ref[nm][1]):+.1f}σ" for i, nm in enumerate(NM))
        print(f"[{w0:5d}, {w0 + 2000:5d}]  " + " | ".join(s) + dev)
    print("last 1000 windows of the kick run:")
    for w0 in range(10000, 14000, 1000):
        v = [mean_err(*SERIES[nm](D[K]), w0, w0 + 1000) for nm in NM]
        print(f"  [{w0}, {w0 + 1000}] " + "  ".join(f"{nm} {m:.4g}±{e:.1g}" for nm, (m, e) in zip(NM, v)))
    open(f"{OUT}/converge_kb01.csv", "w").write("\n".join(rows) + "\n")
    fig, ax = plt.subplots(len(NM), 1, figsize=(11, 11), sharex=True)
    col = {K: "#d94801", L: "#08519c"}
    for a, nm in zip(ax, NM):
        for r in (K, L):
            t, x = SERIES[nm](D[r])
            st_ = 10 if nm == "Q/Q_MHD" else 1
            a.plot(t[::st_], x[::st_], color=col[r], lw=0.3, alpha=0.35)
            a.plot(t[::st_], med50(t, x)[::st_], color=col[r], lw=0.6, alpha=0.8)
            for w0 in range(0, 14000, 2000):
                if t[-1] >= w0 + 1999:
                    m, e = mean_err(t, x, w0, w0 + 2000)
                    a.errorbar(w0 + 1000, m, yerr=e, xerr=1000, color=col[r], fmt="o", ms=4, capsize=2,
                               label=r if (w0 == 0 and nm == NM[0]) else None)
        a.axhline(ref[nm][0], color=col[L], ls="--", lw=0.8)
        a.set_ylabel(nm); a.grid(alpha=0.3)
    ax[0].set_ylim(0, 1.2); ax[0].legend(fontsize=8)
    ax[0].set_title("kappa_beta 0.1: kick E1 vs line; 2000-R/vA window means (dashed: line run's outcome window)")
    ax[-1].set(xlabel="t v_A/R", xlim=(0, 14000))
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_converge_kb01.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
