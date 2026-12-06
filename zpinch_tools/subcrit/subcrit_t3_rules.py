#!/usr/bin/env python3
"""
Subcritical tooling, test 3 (rules part, CPU): campaign.decay_verdict / log_trend / _cap_may_advance on synthetic
E_turb(t), max_y dBx(t) series with known answers (module thresholds, no test overrides).
Copy: flucs/zpinch_tools/subcrit/subcrit_t3_rules.py.   Usage: python subcrit_t3_rules.py [CAMPAIGN_PY]
"""
import importlib.util
import os
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/flucs_work/flucs/zpinch_tools/stage4a/campaign.py")
spec = importlib.util.spec_from_file_location("campaign", path)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

rng = np.random.default_rng(1)
t = np.arange(0.0, 1001.0, 1.0)


def red(n, tau=10.0, sig=0.3):
    """AR(1) noise with correlation time tau (records), std sig."""
    a = np.exp(-1.0 / tau)
    x = np.zeros(n)
    e = rng.normal(0, sig * np.sqrt(1 - a * a), n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def sr(e, dbx):
    return dict(t=t, E_turb=e, dbx=dbx, e_turb0=float(e[0]))


cases = []
lowb = np.full(t.size, 0.2)
# 1 fast exponential decay (1e-3 reached by t ~ 230): decayed at the first check, t_end = 300
cases.append(("exp decay rate 0.03, dBx 0.2, t_end 300", sr(10 * np.exp(-0.03 * t), lowb), 300, "decayed"))
# 2 same with a streamer (max dBx 0.6): never decayed / decaying
cases.append(("exp decay rate 0.03, dBx 0.6, t_end 1000", sr(10 * np.exp(-0.03 * t), np.full(t.size, 0.6)), 1000, None))
# 3 slow decay 0.004 (E/E0 = 0.13 at 500): not decayed; decaying at t_end = 500 (noise sigma 0.3, tau 10)
cases.append(("slow decay rate 0.004 + red noise, t_end 500", sr(10 * np.exp(-0.004 * t + red(t.size)), lowb), 500,
              "decaying"))
# 4 stationary red noise: none (at every t_end 500..1000 in steps of 100)
stat = sr(10 * np.exp(red(t.size)), lowb)
cases.append(("stationary red noise, t_end 500..1000", stat, [500, 600, 700, 800, 900, 1000], None))
# 5 decay to 1e-3 but max dBx 0.55 once inside the 200-window: not decayed; decaying window also sees it
b = lowb.copy()
b[250] = 0.55
cases.append(("exp decay, one dBx = 0.55 at t = 250, t_end 300", sr(10 * np.exp(-0.03 * t), b), 300, None))
# 6 decay below 1e-3 by t = 100, then rising (slope > 0 over the whole last-200 window): not decayed
e6 = 10 * np.exp(-0.05 * t)
e6[t > 100] = e6[t == 100] * np.exp(0.001 * (t[t > 100] - 100))
cases.append(("below 1e-3 but rising over the last 200, t_end 300", sr(e6, lowb), 300, None))

nfail = 0
for name, s, tends, want in cases:
    for te in (tends if isinstance(tends, list) else [tends]):
        got, info = C.decay_verdict(s, te)
        ok = got == want
        nfail += not ok
        extra = "".join(f" {k} {info[k]:.3g}" for k in ("decay_ratio", "decay_slope", "trend_slope", "trend_sigma")
                        if k in info)
        print(f"{'PASS' if ok else 'FAIL'} {name} [t_end {te}]: got {got}, want {want};{extra}")

# optional DECAYING_MIN_RATE (default 0 = off): with ln 2 / 500, a smooth 1e-4 drift is not "decaying", 0.004 is
smooth = sr(np.exp(-1e-4 * t + 0.01 * red(t.size)), lowb)
for rate, s_, want in ((0.0, smooth, "decaying"), (np.log(2) / 500, smooth, None),
                       (np.log(2) / 500, cases[2][1], "decaying")):
    C.DECAYING_MIN_RATE = rate
    got, info = C.decay_verdict(s_, 500)
    nfail += got != want
    print(f"{'PASS' if got == want else 'FAIL'} DECAYING_MIN_RATE {rate:.2e}, series slope {info['trend_slope']:.2e}: "
          f"got {got}, want {want}")
C.DECAYING_MIN_RATE = 0.0

# log_trend sigma calibration: fraction of stationary red-noise windows (500 records) with |slope| > 3 sigma
nf, nt = 0, 400
for _ in range(nt):
    x = red(501)
    s, sg = C.log_trend(np.arange(501.0), np.exp(x))
    nf += abs(s) > 3 * sg
print(f"INFO log_trend: |slope| > 3 sigma in {nf}/{nt} stationary AR(1) windows (tau 10 records, 500 records; "
      f"Gaussian 0.27 %): sigma underestimated for correlated noise (reported, not a pass criterion)")

# cap rule of line-advance
cap = [(dict(slope=-1e-4, sigma=1e-4, dbx_mean=0.8), True), (dict(slope=-4e-4, sigma=1e-4, dbx_mean=0.8), False),
       (dict(slope=2e-4, sigma=1e-5, dbx_mean=0.8), True), (dict(slope=0.0, sigma=1e-4, dbx_mean=0.49), False)]
for tr, want in cap:
    got = C._cap_may_advance(dict(trend500=tr))
    nfail += got != want
    print(f"{'PASS' if got == want else 'FAIL'} cap may advance {tr}: {got}")
print(f"test 3 (rules): {nfail} FAIL")
sys.exit(1 if nfail else 0)
