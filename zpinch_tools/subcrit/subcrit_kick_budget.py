#!/usr/bin/env python3
"""
Subcritical tooling: energy budget of a kick run's first R/vA (where the kick energy goes), from the 0d energy
diagnostic (box averages): E(t), injection, D (= D_kperp + D_kz, hyperdissipation), dE/dt = injection - D.
Integrals by the trapezoid rule on the 0d records (save_time 0.1). The t = 0 record has D = 0 (no step taken yet),
so the first interval underestimates the integral of D slightly (budget residual below).
Copy: flucs/zpinch_tools/subcrit/.   Usage: python subcrit_kick_budget.py RUN [T_MAX=10]
"""
import glob
import os
import sys

import numpy as np
from netCDF4 import Dataset

run = sys.argv[1]
tmax = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
segs = sorted(glob.glob(os.path.join(run, "t[0-9]*", "output.0d.nc")))
cols = ["E", "E_uperp", "E_bperp", "E_dbpar", "E_upar", "injection", "D", "D_kperp", "D_kz", "dEdt"]
T, V = [], {k: [] for k in cols}
for f in segs:
    with Dataset(f) as ds:
        T.append(np.asarray(ds["0/time"][:]))
        for k in cols:
            V[k].append(np.asarray(ds["0/energy"][k][:]))
t = np.concatenate(T)
o = np.argsort(t, kind="stable")
t = t[o]
V = {k: np.concatenate(v)[o] for k, v in V.items()}
trap = getattr(np, "trapezoid", None) or np.trapz
print(f"{os.path.basename(os.path.abspath(run))}: 0d records every {np.median(np.diff(t)):.3g} R/vA; "
      f"E(0) = {V['E'][0]:.4f}")
print(f"{'interval':>9s} {'E(end)':>9s} {'dE':>9s} {'int inj':>8s} {'int D':>9s} {'D_kperp':>8s} {'D_kz':>8s} "
      f"{'inj-D':>9s} {'residual':>8s}  (residual = dE - (inj - D))")
for t1 in (0.5, 1.0, 2.0, 5.0, tmax):
    k = t <= t1 + 1e-9
    i_, d_, dp, dz = (trap(V[x][k], t[k]) for x in ("injection", "D", "D_kperp", "D_kz"))
    de = V["E"][k][-1] - V["E"][0]
    print(f"   0-{t1:<4g} {V['E'][k][-1]:9.3f} {de:9.3f} {i_:8.3f} {d_:9.3f} {dp:8.3f} {dz:8.3f} {i_ - d_:9.3f} "
          f"{de - (i_ - d_):8.3f}")
k = t <= tmax + 1e-9
d_ = trap(V["D"][k], t[k])
print(f"over 0-{tmax:g}: {100 * (V['E'][0] - V['E'][k][-1]) / V['E'][0]:.1f} % of E(0) lost; dissipated "
      f"{d_:.2f} = {100 * d_ / V['E'][0]:.1f} % of E(0) (perpendicular {100 * trap(V['D_kperp'][k], t[k]) / d_:.0f} %, "
      f"parallel {100 * trap(V['D_kz'][k], t[k]) / d_:.0f} % of D), injected {trap(V['injection'][k], t[k]):.2f}")
ts = (0.0, 0.2, 0.5, 1.0, 2.0, 5.0, tmax)
idx = [int(np.argmin(np.abs(t - s))) for s in ts]
print("t        " + " ".join(f"{t[i]:8.2f}" for i in idx))
for x in ("E", "E_uperp", "E_bperp", "E_dbpar", "E_upar", "injection", "D"):
    print(f"{x:9s}" + " ".join(f"{V[x][i]:8.3f}" for i in idx))
