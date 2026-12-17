#!/usr/bin/env python3
"""Section 4: the two decayed runs. Histories (log axes), three-phase fit (plateau, slow decline, collapse) of ln Q and
ln max_y dBx on 50-R/vA block means, decay checks of assess.log with the condition that failed, and a late-decay rule
tested at every 100-R/vA check of all pilot and prod4 runs. Read-only; writes fig4_*.png, decay_checks_*.csv,
late_rule.csv."""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcommon import AN, OUT, PILOT, RUNS, load, runs_of
import campaign as C          # noqa: E402  (path set by pcommon)

DEC = ("K-P04B03-E03-T1", "K-P04B05-E1-T2")
Q_FLOOR = 1e-3


def blocks(t, x, b=50.0, t0=0.0):
    e = np.arange(t0, t[-1] + 1e-6, b)
    i = np.searchsorted(t, e)
    return 0.5 * (e[:-1] + e[1:]), np.array([x[a:c].mean() for a, c in zip(i[:-1], i[1:])])


def three_phase(tb, y):
    """least squares of y(t) = y0 (t < t1), y0 - s1 (t - t1) (t1..t2), then - s2 (t - t2); grid search over t1, t2."""
    best = None
    for i in range(4, len(tb) - 6):
        for j in range(i + 3, len(tb) - 3):
            a = np.clip(tb - tb[i], 0, tb[j] - tb[i])
            b = np.clip(tb - tb[j], 0, None)
            A = np.stack([np.ones_like(tb), -a, -b], 1)
            p, *_ = np.linalg.lstsq(A, y, rcond=None)
            r = float(np.sum((y - A @ p) ** 2))
            if best is None or r < best[0]:
                best = (r, tb[i], tb[j], p)
    return best


def histories(r, D, fits):
    t0, t1 = D["t0"], D["t1"]
    fig, ax = plt.subplots(5, 1, figsize=(11, 15), sharex=True)
    tb, qb = blocks(t0, D["Q"], 10.0)
    ax[0].semilogy(tb, np.where(qb > 0, qb, np.nan), color="#08519c", lw=0.8, label="Q/Q_MHD > 0 (10-R/vA means)")
    ax[0].semilogy(tb, np.where(qb < 0, -qb, np.nan), ".", color="#d94801", ms=2, label="-Q/Q_MHD where < 0")
    ax[0].set_ylim(1e-8, 2)
    for k, c, lab in (("E_at", "k", "E"), ("E_line", "#d94801", "E_line (k_x = k_z = 0)"), ("E_turb", "#08519c", "E_turb = E - E_line"),
                      ("E_xline", "#31a354", "E_xline (k_y = k_z = 0), part of E_turb")):
        ax[1].semilogy(t1, np.maximum(D[k], 1e-6), color=c, lw=0.8, label=lab)
    ax[1].semilogy(t1, np.maximum(D["E_turb"] - D["E_xline"], 1e-6), color="#756bb1", lw=0.8, label="E_turb - E_xline")
    ax[1].semilogy(t0, D["E_kx0"], color="0.6", lw=0.6, ls="--", label="E(k_x = 0)")
    ax[1].axhline(1e-3 * np.interp(50, t1, D["E_turb"]), color="r", lw=1, ls=":", label='"decayed" threshold 1e-3 E_turb(50)')
    ax[2].semilogy(t1, D["dbx_max"], color="#08519c", lw=0.8, label=r"max$_y$ $\delta\bar B_x$")
    ax[2].axhline(0.5, color="r", lw=1, ls=":", label="DBX_MAX = 0.5")
    ax[2].axhline(1, color="0.7", lw=0.8)
    for a, f, n in ((ax[3], "c_B", "B"), (ax[4], "c_upar", "u_par")):
        for k, c in enumerate(("#08519c", "#d94801", "#31a354", "#756bb1")):
            a.semilogy(t1, np.maximum(2 * np.abs(D[f][:, k]), 1e-6), color=c, lw=0.6, label=f"2|c_{k + 1}| of {n}")
    for a, (nm, f) in zip((ax[0], ax[2]), fits.items()):
        _, ta, tc, p = f
        tt = np.linspace(0, f_end[nm], 400)
        a.semilogy(tt, np.exp(p[0] - p[1] * np.clip(tt - ta, 0, tc - ta) - p[2] * np.clip(tt - tc, 0, None)), "r--", lw=1.4,
                   label=f"fit: from {ta:.0f} rate {p[1]:.1e}, from {tc:.0f} rate {p[2]:.1e}")
    for a in ax:
        a.legend(fontsize=7, loc="upper right", ncol=2)
        a.grid(alpha=0.3)
    ax[0].set_title(r)
    ax[-1].set(xlim=(0, t1[-1]), xlabel="t v_A/R")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_decay_{r}.png", dpi=110)
    plt.close(fig)


f_end = {}


def fit_run(r, D):
    """phases: fit of ln(50-R/vA means) from t = 500 until the first block below the floor (Q 1e-3, dBx 0.1)."""
    out = {}
    for nm, t, x, fl in (("Q", D["t0"], D["Q"], Q_FLOOR), ("dbx", D["t1"], D["dbx_max"], 0.1)):
        tb, xb = blocks(t, x)
        stop = int(np.flatnonzero((xb < fl) & (tb > 500))[0])
        m = (tb > 500) & (np.arange(len(tb)) < stop)
        f = three_phase(tb[m], np.log(xb[m]))
        f_end[nm] = tb[stop]
        out[nm] = f
        _, ta, tc, p = f
        s = []
        for a, b in ((ta, tc), (tc, tb[stop])):
            w = (t >= a) & (t < b)
            dec = 10 if nm == "Q" else 1                     # Q: 1-R/vA means (log of a positive quantity)
            xs = x[w][:len(x[w]) // dec * dec].reshape(-1, dec).mean(1)
            ts = t[w][:len(x[w]) // dec * dec].reshape(-1, dec).mean(1)
            ok = xs > 0
            s.append(C.log_trend(ts[ok], xs[ok]))
        print(f"{r} {nm}: plateau {np.exp(p[0]):.3f}; slow decline from {ta:.0f} (rate {p[1]:.2e}; OLS {-s[0][0]:.2e} +- "
              f"{s[0][1]:.1e}); collapse from {tc:.0f} (rate {p[2]:.2e}; OLS {-s[1][0]:.2e} +- {s[1][1]:.1e}); below {fl:g} at "
              f"{tb[stop] - 25:.0f}")
    return out


def checks(r, D):
    rows = []
    for ln in open(f"{PILOT}/{r}/assess.log"):
        m = re.search(r"check-decay (\S+) t=(\S+) E_turb/E_turb\(t=50\) (\S+) slope200 (\S+) max dBx (\S+)"
                      r"(?: slope500 (\S+) \+- (\S+))?", ln)
        if m:
            rows.append([m.group(1)] + [float(x) if x else np.nan for x in m.groups()[1:]])
    t1, b, e = D["t1"], D["dbx_max"], D["E_turb"]
    L = ["t,verdict,ratio_E_turb,slope200,dbx_max200,slope500,sigma500,dbx_max500,decayed_fails,decaying_fails"]
    cnt = {}
    for v, t, ra, s2, d2, s5, sg in rows:
        w = (t1 >= max(t - 500, 50) - 1e-6) & (t1 <= t + 1e-6)
        d5 = float(b[w].max())
        fd = [n for n, bad in (("ratio", not ra < C.DECAY_FRAC), ("slope", not s2 < 0)) if bad] if t >= 300 else ["t<300"]
        fg = [n for n, bad in (("slope/3sigma", not (s5 < 0 and -s5 > 3 * sg)), ("rate<ln2/500", not -s5 >= C.DECAYING_MIN_RATE),
                               ("dBx>=0.5", not d5 < C.DBX_MAX)) if bad] if np.isfinite(s5) else ["t<500"]
        L.append(f"{t:g},{v},{ra:.3e},{s2:.3e},{d2:.3f},{s5:.3e},{sg:.1e},{d5:.3f},{'+'.join(fd)},{'+'.join(fg)}")
        cnt["+".join(fg)] = cnt.get("+".join(fg), []) + [t]
    open(f"{OUT}/decay_checks_{r}.csv", "w").write("\n".join(L) + "\n")
    print(f"{r}: {len(rows)} checks, verdicts {sorted({x[0] for x in rows})}; min E_turb ratio {np.nanmin([x[2] for x in rows]):.3f}")
    for k, v in cnt.items():
        print(f"   decaying fails by {k}: {len(v)} checks, t {v[0]:g}..{v[-1]:g}")
    print("   rate >= ln2/500 at: " + ", ".join(f"{x[1]:g} (rate {-x[5]:.1e}, dBx500 {float(b[(t1 >= x[1] - 500) & (t1 <= x[1])].max()):.2f})"
                                            for x in rows if np.isfinite(x[5]) and -x[5] >= C.DECAYING_MIN_RATE))


def late_rule(W=300.0, tmin=500.0):
    """Candidate late-decay rules evaluated at every check t = 100 j >= 500 of every run, over [t - W, t]:
      X(t) = mean over the window; peak = largest X at this or an earlier check (from t = 500 on);
      A: |<Q>| < 1e-3 (absolute) and max dBx < 0.5;   B: <Q> < 1e-2 peak and max dBx < 0.5;
      C: <E_nz> < 1e-2 peak and max dBx < 0.5, E_nz = E_turb - E_xline (the k_y = k_z = 0 line left out);
      D: B and C together. Columns: first check at which each rule holds, and the smallest ratios (margins)."""
    H = ["campaign", "run", "t_end", "min_Q", "min_Q_over_peak", "min_Enz_over_peak", "min_dbxmax", "A", "B", "C", "D"]
    rows = [",".join(H)]
    for camp in ("subcrit_pilot", "prod4"):
        for r in runs_of(camp):
            D = load(r, camp)
            t0, t1, enz = D["t0"], D["t1"], D["E_turb"] - D["E_xline"]
            te = min(t0[-1], t1[-1])
            R, pq, pe = [], 0.0, 0.0
            for t in np.arange(tmin, te + 1.0, 100.0):
                a, b = (t0 > t - W) & (t0 <= t + .5), (t1 > t - W) & (t1 <= t + .5)
                q, en = float(D["Q"][a].mean()), float(enz[b].mean())
                pq, pe = max(pq, q), max(pe, en)
                R.append((t, abs(q), abs(q) / pq if pq > 0 else np.nan, en / pe, float(D["dbx_max"][b].max())))
            if not R:
                continue
            R = np.array(R)
            lo = R[:, 4] < 0.5
            fire = [(R[:, 1] < 1e-3) & lo, (R[:, 2] < 1e-2) & lo, (R[:, 3] < 1e-2) & lo]
            fire.append(fire[1] & fire[2])
            f = [f"{R[np.flatnonzero(k)[0], 0]:g}" if k.any() else "-" for k in fire]
            rows.append(f"{camp},{r},{te:.0f},{R[:, 1].min():.2e},{np.nanmin(R[:, 2]):.2e},{R[:, 3].min():.2e},{R[:, 4].min():.3f},"
                        + ",".join(f))
    open(f"{OUT}/late_rule.csv", "w").write("\n".join(rows) + "\n")
    X = [x.split(",") for x in rows[1:]]
    print(rows[0])
    for x in X:
        if x[0] == "subcrit_pilot" or any(v != "-" for v in x[7:]):
            print(",".join(x))
    P = [x for x in X if x[0] == "prod4"]
    print(f"prod4: {len(P)} runs; smallest E_nz/peak {min((float(x[5]), x[1]) for x in P)}; smallest Q/peak "
          f"{sorted((float(x[4]), x[1]) for x in P)[:5]}")
    dead = {"K-P04B03-E03-T1", "K-P04B05-E1-T2"}
    print("live pilot runs: smallest Q/peak", min((float(x[4]), x[1]) for x in X if x[0] != "prod4" and x[1] not in dead),
          "E_nz/peak", min((float(x[5]), x[1]) for x in X if x[0] != "prod4" and x[1] not in dead))


if __name__ == "__main__":
    for r in DEC:
        D = load(r)
        fits = fit_run(r, D)
        histories(r, D, fits)
        checks(r, D)
    late_rule()
