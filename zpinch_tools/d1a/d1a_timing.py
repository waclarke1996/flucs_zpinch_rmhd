#!/usr/bin/env python3
"""
D1a 4.6 / 4.7: cost and size of zp_envelopes from runs/d1a_time_{T1,T2}_{all,env} (run.sh = FLUCS in ./run with
timestamped stdout; kyenv save 1, sample 0.25; "all" also has every production diagnostic at production cadence).
  stepping wall time = timestamp(Finished) - timestamp(Starting) (no start-up), ms/step = that / steps
  zp_timing_<out>.txt: ms/call per diag method (GPU-synchronised)
  production cadence (sample 1.0, save 25): kyenv cost per step = ms_sample dt/1 + ms_execute dt/25 (dt = mean step)
  size: zlib storage per record and variable from the HDF5 chunks (one chunk per record), + n_samples/time
Usage: d1a_timing.py [RUNS_DIR]
"""
import glob
import os
import re
import sys

import h5py
import numpy as np

W = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/flucs_work/runs")


def timing_files(d):
    out = {}
    for f in glob.glob(f"{d}/run/zp_timing_*.txt"):
        for line in open(f):
            if line.startswith("#"):
                continue
            k, n, s, ms = line.split()
            out[k] = (int(n), float(s), float(ms))
    return out


res = {}
for tier in ("T1", "T2"):
    for kind in ("all", "env"):
        d = f"{W}/d1a_time_{tier}_{kind}"
        log = open(f"{d}/run.log", errors="replace").read()
        t0 = float(re.search(r"^(\d+\.\d+) Starting at time", log, re.M).group(1))
        m = re.search(r"^(\d+\.\d+) Finished at time ([0-9.e+-]+)", log, re.M)
        t1, tfin = float(m.group(1)), float(m.group(2))
        steps = int(re.search(r"\((\d+) steps\)", log).group(1))
        T = timing_files(d)
        diag_s = sum(v[1] for v in T.values())
        env_s = sum(v[1] for k, v in T.items() if k.startswith("zp_envelopes"))
        res[(tier, kind)] = dict(wall=t1 - t0, steps=steps, dt=tfin / steps, ms_step=1e3 * (t1 - t0) / steps,
                                 diag_ms_step=1e3 * diag_s / steps, env_ms_step=1e3 * env_s / steps,
                                 smp=T["zp_envelopes.sample"], exe=T["zp_envelopes.execute"])
print("GPU: RTX 6000 Ada (heraclesgpu), NOT the production GPU (H200/A100)")
print(f"{'run':8s} {'steps':>6s} {'dt':>8s} {'ms/step':>8s} {'diags':>8s} {'kyenv':>8s} | {'sample ms/call':>15s} "
      f"{'execute ms/call':>16s}")
for (tier, kind), r in res.items():
    print(f"{tier}_{kind:4s} {r['steps']:6d} {r['dt']:8.2e} {r['ms_step']:8.2f} {r['diag_ms_step']:8.3f} "
          f"{r['env_ms_step']:8.4f} | {r['smp'][2]:9.3f} ({r['smp'][0]:3d}) {r['exe'][2]:10.3f} ({r['exe'][0]:3d})")
print("production cadence (sample 1.0, save 25): kyenv ms per step and fraction of the step cost")
for tier in ("T1", "T2"):
    a, e = res[(tier, "all")], res[(tier, "env")]
    ms_s = 0.5 * (a["smp"][2] + e["smp"][2])
    ms_e = 0.5 * (a["exe"][2] + e["exe"][2])
    dt = a["dt"]
    per_step = ms_s * dt / 1.0 + ms_e * dt / 25.0
    step_all = a["ms_step"] - a["env_ms_step"]           # step + other production diags (timing-run cadence)
    step_bare = e["ms_step"] - e["env_ms_step"]          # solver only
    print(f"  {tier}: sample {ms_s:.3f} ms, execute {ms_e:.3f} ms, dt {dt:.2e} -> {per_step * 1e3:.3f} us/step = "
          f"{100 * per_step / step_all:.5f} % of {step_all:.2f} ms/step (with production diags), "
          f"{100 * per_step / step_bare:.5f} % of {step_bare:.2f} ms/step (solver only); "
          f"even sampling every step: {100 * ms_s / step_bare:.2f} %")

print("size per record (zlib, f4), from HDF5 chunk storage")
for tier in ("T1", "T2"):
    f = glob.glob(f"{W}/d1a_time_{tier}_all/run/output.kyenv.nc")[0]
    with h5py.File(f, "r") as h:
        g = h["0/zp_envelopes"]
        nt = g["n_samples"].shape[0]
        per_var = {k: g[k].id.get_storage_size() / nt for k in g if g[k].ndim == 4}
        raw = int(np.prod(g["env_Phi"].shape[1:])) * 4
        rec = sum(per_var.values()) + 16 + 8   # + n_samples, time, dt
    sz = {k: round(v / 1e3, 1) for k, v in per_var.items()}
    print(f"  {tier} ({nt} records, raw {raw / 1e3:.1f} kB/var): per variable kB {sz}")
    print(f"     9 variables: {rec / 1e6:.3f} MB/record -> save 25: {4 * rec / 1e6:.2f} MB per 100 R/vA "
          f"({400 * rec / 1e6:.0f} MB per 1e4); save 50: {2 * rec / 1e6:.2f} MB per 100 ({200 * rec / 1e6:.0f} MB per 1e4); "
          f"with 1b (12 vars, x 12/9): {4 * rec * 12 / 9 / 1e6:.2f} MB per 100 at save 25")
