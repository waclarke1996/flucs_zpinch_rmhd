#!/usr/bin/env python3
"""Section 6: K-P04B05-E1-T1 (nz 256) vs -T2 (nz 512), t = 0-3000: overlay, divergence time, k_z spectra (early
[500, 1500], late [2000, 3000]) and f_analyse.py's resolution numbers, run on symlinked copies of those segments (OUT/f_analyse)
because f_analyse writes analysis.txt into the folder it reads."""
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcommon import HOME, OUT, PILOT, load, med50
from f_analyse import above
from flucs.systems.zpinch_fourier.zpinch_readers import load_diag

A, B = "K-P04B05-E1-T1", "K-P04B05-E1-T2"
WIN = {"early": (500, 1500), "late": (2000, 3000)}
KZMAX = {A: (256 - 1) // 3, B: (512 - 1) // 3}


def diverge(D):
    """first time the relative difference |X_T1 - X_T2| / mean of 10-R/vA means exceeds 10, 25, 50 % (and stays: next 50)."""
    for nm, f in (("E", lambda d: (d["t0"], d["E0"])), ("E_turb", lambda d: (d["t1"], d["E_turb"])),
                  ("2|c1|", lambda d: (d["t1"], 2 * np.abs(d["c_B"][:, 0]))), ("Q", lambda d: (d["t0"], d["Q"]))):
        (ta, xa), (tb, xb) = f(D[A]), f(D[B])
        w = 1.0 if ta[1] - ta[0] < 0.5 else 2.0
        e = np.arange(0, 1000, w)
        m = lambda t, x: np.array([x[(t >= q) & (t < q + w)].mean() for q in e])
        a, b = m(ta, xa), m(tb, xb)
        rel = np.abs(a - b) / (0.5 * (np.abs(a) + np.abs(b)))
        n = int(20 / w)
        s = []
        for th in (0.1, 0.25, 0.5):
            k = [i for i in range(len(e) - n) if np.median(rel[i:i + n]) > th and rel[i] > th]
            s.append(f">{th:.0%} from t = {e[k[0]]:.0f}" if k else f">{th:.0%} never")
        print(f"  {nm}: " + ", ".join(s))


def main():
    D = {r: load(r) for r in (A, B)}
    col = {A: "#08519c", B: "#d94801"}
    diverge(D)
    fig, ax = plt.subplots(5, 1, figsize=(11, 14), sharex=True)
    for r in (A, B):
        d = D[r]
        t, q = d["t0"][::10], d["Q"][::10]
        for a, (tt, x, n) in zip(ax, ((t, q, "Q/Q_MHD"), (d["t1"], d["E_turb"], "E_turb"), (d["t1"], d["dbx_max"], "max_y dBx"),
                                      (d["t1"], 2 * np.abs(d["c_B"][:, 0]), "2|c_1(B)|"), (d["t1"], 2 * np.abs(d["c_B"][:, 1]), "2|c_2(B)|"))):
            m = tt <= 3000
            a.plot(tt[m], x[m], color=col[r], lw=0.3, alpha=0.5)
            a.plot(tt[m], med50(tt, x)[m], color=col[r], lw=1.4, label=r[-2:] + (" (nz 256)" if r == A else " (nz 512)"))
            a.set_ylabel(n)
            a.grid(alpha=0.3)
            if n == "max_y dBx":
                [a.axhline(k, color="0.6", lw=0.8) for k in (1, 2)]
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, 2)
    ax[1].set_yscale("log"); ax[1].set_ylim(0.5, 50)
    ax[4].set_yscale("log"); ax[4].set_ylim(1e-3, 1)
    ax[0].legend()
    ax[0].set_title("kappa_P 0.8, kappa_beta 0.2, kick E1: T1 vs T2 (50-R/vA medians over raw)")
    ax[-1].set(xlim=(0, 3000), xlabel="t v_A/R")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6_T1T2_overlay.png", dpi=110); plt.close(fig)
    for r in (A, B):
        m = med50(D[r]["t1"], D[r]["dbx_max"])
        t = D[r]["t1"]
        print(f"  {r}: med50 max dBx first >= 0.75 at {t[np.argmax(m >= .75)]:.0f}, >= 1.5 at "
              f"{t[np.argmax(m >= 1.5)] if (m >= 1.5).any() else -1:.0f}; means 200-400 {D[r]['dbx_max'][(t > 200) & (t < 400)].mean():.2f}, "
              f"500-1000 {D[r]['dbx_max'][(t > 500) & (t < 1000)].mean():.2f}")

    # ---- k_z spectra
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    print("  k_z spectra: run window  E  Eout_z (k_z > 2/3 k_z,max)  E(k_z > 56)/E  kz_rms  E(85)/E(1)")
    for a, (wn, (w0, w1)) in zip(ax, WIN.items()):
        for r in (A, B):
            fs = [f"{PILOT}/{r}/t{k:04d}/output.1d.nc" for k in range(w0 + 100, w1 + 1, 100)]
            t, S = load_diag(fs, "zp_spectra", ["E_kz", "D_perp_kz", "D_par_kz"])
            kz, Ez = S["kz"], S["E_kz"].mean(axis=0)
            Km = KZMAX[r]
            eo = Ez[kz > 2 / 3 * Km].sum() / Ez.sum()
            print(f"   {r[-2:]} {wn:5s} [{w0}, {w1}] n {len(t)}  {Ez.sum():6.2f}  {eo:.2e}  {Ez[kz > 56].sum() / Ez.sum():.2e}  "
                  f"{np.sqrt((Ez * kz ** 2).sum() / Ez.sum()):.2f}  {Ez[min(85, len(Ez) - 1)] / Ez[1]:.1e}  "
                  f"f_par {S['D_par_kz'].mean(0).sum() / (S['D_par_kz'].mean(0).sum() + S['D_perp_kz'].mean(0).sum()):.2f}")
            a.loglog(kz[1:], Ez[1:] / Ez.sum(), color=col[r], label=f"{r[-2:]}: E_out,z {eo:.1e}")
            a.axvline(2 / 3 * Km, color=col[r], ls=":", lw=1)
        a.set(title=f"{wn} [{w0}, {w1}]", xlabel="|k_z|", ylabel="E(k_z) / E", ylim=(1e-10, 1))
        a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6_T1T2_kz.png", dpi=110); plt.close(fig)

    # ---- f_analyse on symlinked segments
    for r in (A, B):
        for wn, (w0, w1) in WIN.items():
            d = f"{OUT}/f_analyse/{r}_{wn}"
            os.makedirs(d, exist_ok=True)
            for k in range(w0 + 100, w1 + 1, 100):
                p = f"{d}/t{k:04d}"
                if not os.path.islink(p):
                    os.symlink(f"{PILOT}/{r}/t{k:04d}", p)
            o = subprocess.run([sys.executable, f"{HOME}/runs/stage4a/f_analyse.py", d, "--t0", str(w0)], capture_output=True, text=True)
            L = o.stdout.splitlines()
            print(f"--- f_analyse {r} {wn}" + ("" if o.returncode == 0 else f" FAILED {o.stderr[-300:]}"))
            on = False
            for x in L:
                if x.startswith(("1D spectra", "maps per", "pass/fail")):
                    on = True
                if not x.strip():
                    on = False
                if on:
                    print("  " + x[:230])


if __name__ == "__main__":
    main()
