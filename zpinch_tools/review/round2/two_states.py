#!/usr/bin/env python3
"""Section 3.4: kappa_beta 0.2828, U04-B06-T1 (continued upwards from L04-B05's state) vs L04-B06-T1 (line from above).
Levels of max_y dBx (pilot_1e4/levels.py rule: 50-R/vA running median, leave +-0.5 for >= 300), time near each integer,
window values, harmonics of B and upar, profiles, terraces, E_xline. Also the first levels of the three new runs.
Figures fig_levels_U04-B06-T1.png, fig_levels_L04-B06-T1.png, fig_two_states_profiles.png; levels_round2.csv."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rcommon import OUT, SERIES, load, med50, mean_err, nums, profiles
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pilot_1e4"))
from levels import changes          # noqa: E402  (the pilot report's rule, unchanged)

U, L = "U04-B06-T1", "L04-B06-T1"
COL = {U: "#238b45", L: "#08519c"}
TOL = 0.25


def near_table(t, x, w0, w1):
    """fraction of records in [w0, w1] with |x - k| <= TOL for k = 0..5, and in between."""
    m = (t >= w0) & (t <= w1)
    v = x[m]
    k = np.rint(v)
    near = np.abs(v - k) <= TOL
    out = {int(j): float(np.mean(near & (k == j))) for j in range(0, 6)}
    out["between"] = float(np.mean(~near))
    return out


def dwell(t, x):
    """visits: maximal runs of records whose nearest integer is k and |x - k| <= TOL; returns per k: count of visits >= 50,
    their median and longest duration; and the transitions between consecutive visits (>= 50) of different k."""
    k = np.rint(x).astype(int)
    lab = np.where(np.abs(x - k) <= TOL, k, -1)
    runs, i = [], 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and lab[j + 1] == lab[i]:
            j += 1
        runs.append((lab[i], t[i], t[j]))
        i = j + 1
    vis = [r for r in runs if r[0] >= 0 and r[2] - r[1] >= 50]
    tr = [(b[1], a[0], b[0]) for a, b in zip(vis, vis[1:]) if a[0] != b[0]]
    return vis, tr


def main():
    D = {r: load(r) for r in (U, L)}
    rows = ["run,t,from,to"]
    for r in (U, L, "K-P04B05-E1p-T2", "C-P04B05-1P-T2"):
        d = D[r] if r in D else load(r)
        t, b = d["t1"], d["dbx_max"]
        m = med50(t, b)
        lev0, ch, pend = changes(t, m)
        print(f"{r}: first level {lev0}; changes " + (", ".join(f"{x[0]:.0f}: {x[1]}->{x[2]}" for x in ch) or "none")
              + (f"; pending: beyond {pend[1]} since {pend[0]:.0f}" if pend else ""))
        rows += [f"{r},{x[0]:.1f},{x[1]},{x[2]}" for x in ch]
        e = np.arange(0, t[-1] + 1, 500)
        print("   500-medians of max dBx: " + " ".join(f"{np.median(b[(t >= a) & (t < a + 500)]):.2f}" for a in e[:-1]))
    open(f"{OUT}/levels_round2.csv", "w").write("\n".join(rows) + "\n")

    print("\n3.4 time near each integer (|x - k| <= 0.25), raw records / 50-R/vA running median")
    for r in (U, L):
        d = D[r]
        w = nums(r)["window"]
        for nm, x in (("max", d["dbx_max"]), ("-min", -d["dbx_min"])):
            for lab, (a, b) in (("whole run", (300, d["t1"][-1])), ("window", w)):
                ra = near_table(d["t1"], x, a, b)
                mm = near_table(d["t1"], med50(d["t1"], x), a, b)
                print(f"  {r} {nm:4s} {lab:9s} [{a:.0f}, {b:.0f}]: " + "  ".join(
                    f"{k}: {ra[k]:.0%}/{mm[k]:.0%}" for k in list(range(1, 6)) + ["between"] if ra[k] + mm[k] > 0.004))
        m_ = (d["t1"] >= w[0]) & (d["t1"] <= w[1])
        for nm, x in (("max", d["dbx_max"][m_]), ("-min", -d["dbx_min"][m_])):
            e = [0, 1.75, 2.25, 2.5, 2.75, 3.25, 3.5, 3.75, 4.25, 4.5, 9]
            h = np.histogram(x, e)[0] / len(x)
            print(f"  {r} {nm} bands in window: " + " ".join(f"[{a},{b}) {v:.1%}" for a, b, v in zip(e, e[1:], h) if v > 0))
        x = d["dbx_max"]
        q = np.percentile(x[(d["t1"] >= w[0]) & (d["t1"] <= w[1])], [1, 10, 50, 90, 99])
        print(f"  {r} max dBx percentiles 1/10/50/90/99 in window: " + " ".join(f"{v:.2f}" for v in q))
    print("\n3.4 visits >= 50 R/vA within +-0.25 of an integer (raw max dBx) and transitions, U04-B06-T1, t >= 300")
    d = D[U]
    s = d["t1"] >= 300
    vis, tr = dwell(d["t1"][s], d["dbx_max"][s])
    for k in sorted({v[0] for v in vis}):
        du = np.array([v[2] - v[1] for v in vis if v[0] == k])
        print(f"  level {k}: {len(du)} visits, total {du.sum():.0f}, median {np.median(du):.0f}, longest {du.max():.0f}")
    print(f"  transitions between visits of different levels: {len(tr)}; first ones: "
          + ", ".join(f"{x[0]:.0f}: {x[1]}->{x[2]}" for x in tr[:12]))
    mU = med50(d["t1"], d["dbx_max"])[s]
    vis_m, tr_m = dwell(d["t1"][s], mU)
    for k in sorted({v[0] for v in vis_m}):
        du = np.array([v[2] - v[1] for v in vis_m if v[0] == k])
        print(f"  (50-median) level {k}: {len(du)} visits, total {du.sum():.0f}, median {np.median(du):.0f}, longest {du.max():.0f}")
    print(f"  (50-median) transitions: {len(tr_m)}: " + ", ".join(f"{x[0]:.0f}: {x[1]}->{x[2]}" for x in tr_m[:20]))

    print("\n3.4 window values (outcome windows; numbers.json)")
    keys = ["Q_over_QMHD", "dbx_max", "dbx_negmin", "n", "frac_near_n", "E_turb", "E_xline", "E_line", "amp1_B", "amp2_B", "amp3_B",
            "amp4_B", "amp1_upar", "amp2_upar", "amp3_upar", "amp4_upar", "ratio1_upar_B_abs", "A7_tau_int_k1", "A6_residual_rms_ratio"]
    for k in keys:
        s_ = []
        for r in (U, L):
            v = nums(r)["numbers"].get(k) or {}
            e = v.get("error")
            s_.append(f"{v.get('value'):.4g}" + (f" ± {e:.2g}" if e is not None else ""))
        print(f"  {k:22s} U04 {s_[0]:20s} L04 {s_[1]}")
    for r in (U, L):
        Nn = nums(r)["numbers"]
        for tag in ("B", "upar"):
            c = Nn[f"A6_coeffs_{tag}"]
            print(f"  {r} 2|c_k| of time-averaged <{tag}> k=1..4: " + " ".join(f"{np.hypot(a, b):.4f}" for a, b in zip(c["a"][:4], c["b"][:4])))
        print(f"  {r} terraces: " + " ".join(f"{x['value']:+.3f}({x['width']:.2f})" for x in Nn["A6_terraces"]["value"])
              + f"; zero crossings {len(Nn['A6_zero_crossings']['value'])}")
    # profiles
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in (U, L):
        y, pB, pu = profiles(D[r])
        w = nums(r)["window"]
        ax[0].plot(y, pB, color=COL[r], label=f"{r} [{w[0]:.0f}, {w[1]:.0f}]")
        ax[1].plot(y, pu, color=COL[r])
    ax[0].set(xlabel="y (streamer frame)", ylabel="<dB_x>(y)", title="kappa_beta 0.2828"); ax[1].set(xlabel="y", ylabel="<u_par>(y)")
    ax[0].legend(fontsize=8); [a.grid(alpha=0.3) for a in ax]
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_two_states_profiles.png", dpi=100); plt.close(fig)
    # level figures
    for r in (U, L):
        d = D[r]
        t, b, c = d["t1"], d["dbx_max"], -d["dbx_min"]
        m = med50(t, b)
        lev0, ch, _ = changes(t, m)
        w = nums(r)["window"]
        fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
        for k in range(0, 6):
            ax[0].axhline(k, color="0.75", lw=0.8, zorder=0)
        ax[0].axvspan(*w, color="0.93", zorder=-1, label=f"window [{w[0]:.0f}, {w[1]:.0f}]")
        ax[0].plot(t, b, color="#9ecae1", lw=0.4); ax[0].plot(t, c, color="#fdd0a2", lw=0.4)
        ax[0].plot(t, m, color="#08519c", lw=1.2, label="max_y dBx (50-median)")
        ax[0].plot(t, med50(t, c), color="#d94801", lw=1.0, label="-min_y dBx (50-median)")
        for x in ch:
            ax[0].axvline(x[0], color="k", ls=":", lw=1)
            ax[0].annotate(f"{x[1]}→{x[2]}", (x[0], 0.1), fontsize=8)
        ax[0].set(ylim=(0, 5.5), ylabel="dBx extrema", title=r); ax[0].legend(fontsize=7, ncol=3, loc="upper right")
        tq, q = SERIES["Q/Q_MHD"](d)
        ax[1].plot(tq[::10], q[::10], color="0.6", lw=0.3); ax[1].plot(tq, med50(tq, q), color="k", lw=1)
        ax[1].set(ylim=(0, 3), ylabel="Q/Q_MHD", xlabel="t v_A/R", xlim=(0, t[-1]))
        fig.tight_layout(); fig.savefig(f"{OUT}/fig_levels_{r}.png", dpi=100); plt.close(fig)
    # same-window comparison of Q, dBx (last 5600 of both)
    print("\n3.4 same window [4400, 10000] for both:")
    for nm in ("Q/Q_MHD", "max_y dBx", "-min_y dBx", "E_xline", "2|c1(B)|", "2|c3(B)|"):
        print(f"  {nm:10s} " + "   ".join(f"{r[:3]} {mean_err(*SERIES[nm](D[r]), 4400, 10000)[0]:.4g} ± {mean_err(*SERIES[nm](D[r]), 4400, 10000)[1]:.2g}"
                                         for r in (U, L)))


if __name__ == "__main__":
    main()
