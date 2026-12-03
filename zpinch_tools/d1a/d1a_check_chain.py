#!/usr/bin/env python3
"""
D1a 4.5: window/restart semantics of zp_envelopes on the tiny chain runs/d1a_test_chain/chain (48x24x48, A2, 4 x 5 R/vA
segments, test cadence: kyenv save 5, sample 1; kytavg (zp_streamer_kzkx) has the same windows and is the reference).
Checks: strictly increasing record times, unique grid indices rint(t/5), n_samples = 1 at t = 0 and save/sample = 5
elsewhere, one record per grid point 0..20 with each segment ending on its own grid point (restart continuity), the
same times and n_samples as zp_streamer_kzkx, the static fields, and dedup through load_diag / envelopes (the first
segment passed twice must give the same records as passing it once).
Usage: d1a_check_chain.py [CHAIN_DIR]
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/flucs_work/flucs/src"))
from flucs.systems.zpinch_fourier.zpinch_readers import envelopes, load_diag  # noqa: E402

R = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/flucs_work/runs/d1a_test_chain/chain")
segs = sorted(glob.glob(f"{R}/t[0-9][0-9][0-9][0-9]/output.kyenv.nc"))
nfail = 0


def rep(name, ok, info=""):
    global nfail
    nfail += not ok
    print(f"  {name:60s} {info:28s} {'PASS' if ok else 'FAIL'}")


print(f"segments: {[os.path.basename(os.path.dirname(s)) for s in segs]}")
per_seg = []
for s in segs:
    E = envelopes([s])
    per_seg.append((os.path.basename(os.path.dirname(s)), E["t"], E["n_samples"]))
    print(f"  {per_seg[-1][0]}: t = {np.round(E['t'], 4)}, n_samples = {E['n_samples']}")
E = envelopes(segs)
t, n = E["t"], E["n_samples"]
k = np.rint(t / 5.0)
rep("strictly increasing times", bool(np.all(np.diff(t) > 0)), f"{len(t)} records")
rep("unique grid indices rint(t/5)", len(np.unique(k)) == len(k), f"{k.astype(int)}")
rep("one record per grid point 0..20", np.array_equal(k, np.arange(5)), "")
rep("records within one dt of the grid point", bool(np.all((t - 5 * k >= -1e-8) & (t - 5 * k < 0.05))),
    f"max t - grid {np.max(t - 5 * k):.1e}")
rep("n_samples = 1 at t = 0, 5 elsewhere", n[0] == 1 and bool(np.all(n[1:] == 5)), f"{n}")
ends = [(name, tt[-1]) for name, tt, _ in per_seg]
rep("each segment ends with its own end grid point",
    all(abs(te - int(name[1:])) < 0.05 for name, te in ends), f"{[round(te, 3) for _, te in ends]}")
tk, K = load_diag(segs and [s.replace("kyenv", "kytavg") for s in segs], "zp_streamer_kzkx")
rep("same times and n_samples as zp_streamer_kzkx", np.allclose(tk, t) and np.array_equal(K["n_samples"], n), "")
rep("static fields", E["M_x"] == 8 and E["M_z"] == 6 and E["ny_out"] == 2 * 7 + 1 and abs(E["Lx"] - 4 * np.pi) < 1e-12,
    f"M_x {E['M_x']} M_z {E['M_z']} ny_out {E['ny_out']}")
fin = all(np.all(np.isfinite(E[v][:, :, 1:])) for v in ("env_Phi", "flux_Psi"))
rep("finite values in used slots, NaN in unused", fin and bool(np.all(np.isnan(E["env_Phi"][:, : E["M_z"] + 1, 0]))), "")
# dedup: the duplicate-record pattern of the pre-fix trigger (DIAGNOSTICS.md 1): a second record of the same grid point
# one step later. Built on a scratch copy of the first segment (input.toml next to it gives the period).
import shutil, tempfile  # noqa: E401,E402
from netCDF4 import Dataset  # noqa: E402
tmp = tempfile.mkdtemp(dir=os.environ.get("D1A_SCRATCH"))
shutil.copy(segs[0], f"{tmp}/output.kyenv.nc")
shutil.copy(os.path.join(os.path.dirname(segs[0]), "input.toml"), f"{tmp}/input.toml")
with Dataset(f"{tmp}/output.kyenv.nc", "a") as ds:
    g = ds["0"]
    nt = len(g["time"])
    g["time"][nt] = g["time"][nt - 1] + 1e-4
    g["dt"][nt] = g["dt"][nt - 1]
    sub = g["zp_envelopes"]
    for v in sub.variables:
        if sub[v].dimensions[:1] == ("time",):
            sub[v][nt] = sub[v][nt - 1] * 2.0      # different values: the first (on-time) record must be kept
D = envelopes([f"{tmp}/output.kyenv.nc"] + segs[1:])
_, Dn = load_diag([f"{tmp}/output.kyenv.nc"], "zp_envelopes", dedup=False)
rep("dedup: duplicate record (t = 5 + 1e-4) dropped, first kept", np.array_equal(D["t"], t)
    and all(np.array_equal(D[v], E[v], equal_nan=True) for v in ("env_Phi", "flux_upar_M")) and len(Dn["n_samples"]) == 3,
    f"{len(D['t'])} kept of {len(t) + 1}")
shutil.rmtree(tmp)
w = n.astype(float)
rep("run mean weighted by n_samples", np.allclose(E["mean"]["env_Phi"], np.tensordot(w, E["env_Phi"], 1) / w.sum(),
                                                 equal_nan=True), "")
print(f"chain checks: {nfail} FAIL")
