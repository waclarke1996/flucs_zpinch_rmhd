#!/usr/bin/env python3
"""Section 3.1-3.3 (kappa_beta 0.2, kick E1):
  3.1  logged kick lines of K-P04B05-E1-T1 and K-P04B05-E1p-T2 (t0100/run.log) and their t = 0 records;
  3.2  K-P04B05-E1-T1 (nz 256) vs K-P04B05-E1p-T2 (same field, padded to nz 512), t = 0-5000: divergence, overlay
       (fig_pair_overlay.png), window means over the same window;
  3.3  C-P04B05-1P-T2 (T2 restart from K-P04B05-E1-T1 at t = 1e4) vs its donor: first 500 after the restart, window means,
       time-averaged profiles (fig_tier_profiles.png), k_z spectra (fig_kz.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rcommon import OUT, PILOT, SERIES, load, med50, mean_err, nums, profiles
from flucs.systems.zpinch_fourier.zpinch_readers import load_diag

T1, P2, C2 = "K-P04B05-E1-T1", "K-P04B05-E1p-T2", "C-P04B05-1P-T2"
COL = {T1: "#08519c", P2: "#d94801", C2: "#238b45"}
KZMAX = {256: (256 - 1) // 3, 512: (512 - 1) // 3}
NAMES = ["Q/Q_MHD", "E_turb", "max_y dBx", "-min_y dBx", "2|c1(B)|", "2|c2(B)|"]


def bins(t, x, w, t1):
    e = np.arange(0, t1, w)
    i = np.searchsorted(t, e)
    j = np.searchsorted(t, e + w)
    return e, np.array([x[a:b].mean() if b > a else np.nan for a, b in zip(i, j)])


def diverge(D):
    print("3.2 divergence T1 vs padded T2 (relative difference of 1-R/vA means; 'from t' = first bin above the threshold whose "
          "next 20 R/vA have a median above it too)")
    for nm in ("E", "Q/Q_MHD", "E_turb", "2|c1(B)|", "max_y dBx"):
        f = (lambda d: (d["t0"], d["E0"])) if nm == "E" else SERIES[nm]
        (ta, xa), (tb, xb) = f(D[T1]), f(D[P2])
        e, a = bins(ta, xa, 1.0, 5000)
        _, b = bins(tb, xb, 1.0, 5000)
        rel = np.abs(a - b) / (0.5 * (np.abs(a) + np.abs(b)))
        s = []
        for th in (1e-4, 1e-3, 1e-2, 0.1, 0.5):
            k = [i for i in range(len(e) - 20) if rel[i] > th and np.nanmedian(rel[i:i + 20]) > th]
            s.append(f">{th:g} from {e[k[0]]:.0f}" if k else f">{th:g} never")
        pts = ", ".join(f"t={x}: {rel[x]:.1e}" for x in (0, 1, 10, 30, 50, 100, 200))
        print(f"  {nm:10s} " + "; ".join(s) + f"   [{pts}]")


def main():
    D = {r: load(r) for r in (T1, P2, C2)}
    # ---- 3.1
    print("3.1 kick lines")
    for r in (T1, P2):
        L = [x.strip() for x in open(f"{PILOT}/{r}/t0100/run.log") if "Kick:" in x]
        print(f"  {r}: {L[0] if L else 'no Kick line'}")
        print(f"     t = 0 record: E = {D[r]['E0'][0]:.16e}, Q/Q_MHD = {D[r]['Q'][0]:.16e}")
    # ---- 3.2
    diverge(D)
    fig, ax = plt.subplots(len(NAMES), 1, figsize=(11, 15), sharex=True)
    for r in (T1, P2):
        for a, nm in zip(ax, NAMES):
            t, x = SERIES[nm](D[r])
            if nm == "Q/Q_MHD":
                t, x = t[::10], x[::10]
            m = t <= 5000
            a.plot(t[m], x[m], color=COL[r], lw=0.3, alpha=0.4)
            a.plot(t[m], med50(t, x)[m], color=COL[r], lw=1.3, label=f"{r} (nz {nums(r)['A1']['grid'][2]})")
            a.set_ylabel(nm); a.grid(alpha=0.3)
    ax[0].set_ylim(0, 1.5); ax[1].set_yscale("log"); ax[5].set_yscale("log")
    ax[0].legend(fontsize=8); ax[0].set_title("kappa_beta 0.2, kick E1, same field: T1 vs padded T2 (50-R/vA medians over raw)")
    ax[-1].set(xlim=(0, 5000), xlabel="t v_A/R")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_pair_overlay.png", dpi=100); plt.close(fig)
    w = tuple(nums(P2)["window"])
    print(f"3.2 window means over the A8 window of {P2} [{w[0]:.0f}, {w[1]:.0f}]; also T1's own outcome window")
    wT1 = tuple(nums(T1)["window"])
    for nm in NAMES + ["2|c3(B)|"]:
        v = [mean_err(*SERIES[nm](D[r]), *w) for r in (T1, P2)] + [mean_err(*SERIES[nm](D[T1]), *wT1)]
        print(f"  {nm:10s} T1 {v[0][0]:.4g} ± {v[0][1]:.2g}   T2p {v[1][0]:.4g} ± {v[1][1]:.2g}   diff {(v[1][0] - v[0][0]):+.3g} "
              f"({(v[1][0] - v[0][0]) / np.hypot(v[0][1], v[1][1]):+.1f} sigma)   T1 [{wT1[0]:.0f}, {wT1[1]:.0f}] {v[2][0]:.4g} ± {v[2][1]:.2g}")
    print("3.2 window means over [3700, 5000] (both flat; T1 still rises until ~3600)")
    for nm in NAMES + ["2|c3(B)|"]:
        a, b = (mean_err(*SERIES[nm](D[r]), 3700, 5000) for r in (T1, P2))
        print(f"  {nm:10s} T1 {a[0]:.4g} ± {a[1]:.2g}   T2p {b[0]:.4g} ± {b[1]:.2g}   ({(b[0] - a[0]) / np.hypot(a[1], b[1]):+.1f} sigma)")
    for r in (T1, P2):
        m = med50(D[r]["t1"], 2 * np.abs(D[r]["c_B"][:, 0]))
        print(f"  {r}: 50-median of 2|c1(B)| first >= 2.2 at t = {D[r]['t1'][np.argmax(m >= 2.2)]:.0f}")
    # ---- 3.3 restart transient
    d, c = D[T1], D[C2]
    print(f"3.3 C-P04B05-1P-T2: restart from {nums(C2)['A1']['donor']} at {nums(C2)['A1']['donor_t_state']:.2f}; donor values: "
          "last 500 (9500-10000) and donor window; C: 0-10, 10-50, 50-100, 100-200, 200-300, 300-500, 500-5000 (window)")
    wC = tuple(nums(C2)["window"])
    for nm in NAMES + ["E_xline"]:
        td, xd = SERIES[nm](d)
        tc, xc = SERIES[nm](c)
        last = np.mean(xd[(td >= 9500) & (td <= 10001)])
        seg = [np.mean(xc[(tc >= a) & (tc < b)]) for a, b in ((0, 10), (10, 50), (50, 100), (100, 200), (200, 300), (300, 500))]
        mc, ec = mean_err(tc, xc, *wC)
        md, ed = mean_err(td, xd, *wT1)
        print(f"  {nm:10s} donor end {xd[-1]:.4g}, last500 {last:.4g}, window {md:.4g} ± {ed:.2g} | C start {xc[0]:.4g}; "
              + " ".join(f"{s:.4g}" for s in seg) + f" | C window {mc:.4g} ± {ec:.2g} ({(mc - md) / np.hypot(ec, ed):+.1f} sigma)")
    # restart figure: donor 9000-10000 then C at t + 1e4
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for a, nm in zip(ax, ["Q/Q_MHD", "E_turb", "max_y dBx", "2|c2(B)|"]):
        for r, off in ((T1, 0.0), (C2, 1e4)):
            t, x = SERIES[nm](D[r])
            m = (t + off >= 9000) & (t + off <= 11000)
            a.plot(t[m] + off, x[m], color=COL[r], lw=0.4, alpha=0.6)
            a.plot(t[m] + off, med50(t, x)[m], color=COL[r], lw=1.3, label=r)
        a.axvline(1e4, color="k", ls=":"); a.set_ylabel(nm); a.grid(alpha=0.3)
    ax[0].legend(fontsize=8); ax[0].set_title("T1 -> T2 restart at t = 1e4 (C time shifted by 1e4)")
    ax[-1].set(xlabel="t v_A/R (donor time)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_tier_restart.png", dpi=100); plt.close(fig)
    # profiles
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in (T1, C2, P2):
        y, pB, pu = profiles(D[r])
        w_ = nums(r)["window"]
        ax[0].plot(y, pB, color=COL[r], label=f"{r} [{w_[0]:.0f}, {w_[1]:.0f}]")
        ax[1].plot(y, pu, color=COL[r])
        Nn = nums(r)["numbers"]
        print(f"  profile {r}: terraces " + " ".join(f"{x['value']:+.3f}({x['width']:.2f})" for x in Nn["A6_terraces"]["value"])
              + "; 2|c_k| of <B> k=1..4 " + " ".join(f"{np.hypot(a_, b_):.4f}" for a_, b_ in
                                                     zip(Nn["A6_coeffs_B"]["a"][:4], Nn["A6_coeffs_B"]["b"][:4]))
              + f"; max|<B>| {np.abs(pB).max():.4f}")
    yT, pT, uT = profiles(D[T1])
    for r in (C2, P2):
        _, pB, pu = profiles(D[r])
        print(f"  max |<B>_{r} - <B>_T1| = {np.abs(pB - pT).max():.4f}, of upar {np.abs(pu - uT).max():.4f}")
    ax[0].set(xlabel="y (streamer frame)", ylabel="<dB_x>(y)"); ax[1].set(xlabel="y", ylabel="<u_par>(y)")
    ax[0].legend(fontsize=8); [a.grid(alpha=0.3) for a in ax]
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_tier_profiles.png", dpi=100); plt.close(fig)
    # k_z spectra
    print("3.3 k_z spectra (zp_spectra E_kz, 100-R/vA segments): run window  n  E  E_out,z (k_z > 2/3 k_z,max)  E(k_z>56)/E  kz_rms  f_par")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for r, (w0, w1), ls in ((T1, (9000, 10000), "-"), (C2, (0, 500), ":"), (C2, (500, 1500), "--"), (C2, (4000, 5000), "-"),
                            (P2, (4000, 5000), "-")):
        fs = [f"{PILOT}/{r}/t{k:04d}/output.1d.nc" for k in range(w0 + 100, w1 + 1, 100)]
        t, S = load_diag(fs, "zp_spectra", ["E_kz", "D_perp_kz", "D_par_kz"])
        kz, Ez = S["kz"], S["E_kz"].mean(axis=0)
        Km = KZMAX[nums(r)["A1"]["grid"][2]]
        eo = Ez[kz > 2 / 3 * Km].sum() / Ez.sum()
        fpar = S["D_par_kz"].mean(0).sum() / (S["D_par_kz"].mean(0).sum() + S["D_perp_kz"].mean(0).sum())
        print(f"  {r:16s} [{w0}, {w1}] n {len(t)}  {Ez.sum():7.3f}  {eo:.2e}  {Ez[kz > 56].sum() / Ez.sum():.2e}  "
              f"{np.sqrt((Ez * kz ** 2).sum() / Ez.sum()):.2f}  {fpar:.3f}")
        ax.loglog(kz[1:], Ez[1:] / Ez.sum(), color=COL[r], ls=ls, label=f"{r} [{w0}, {w1}]: E_out,z {eo:.1e}")
        ax.axvline(2 / 3 * Km, color=COL[r], ls=":", lw=0.8)
    ax.set(xlabel="|k_z|", ylabel="E(k_z) / E", ylim=(1e-12, 1)); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_kz.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
