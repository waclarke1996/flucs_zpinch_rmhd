#!/usr/bin/env python3
"""
Subcritical tooling: the "decaying" rule (campaign.decay_verdict) applied to SATURATED prod4 runs (read-only), at
t_end = 500, 600, ... (as check-decay would after each segment). Prints, per run: tau_int of ln E_turb, <max_y dBx>,
and per check the single-check verdict of decay_verdict (. none, d decaying, D decayed; for a slope < -3 sigma
without a verdict: r = rate < DECAYING_MIN_RATE (dBx guard passed), g = blocked by the dBx guard, max_y dBx >= DBX_MAX
in the window, whatever the rate) with slope/sigma (current campaign.py: block-bootstrap sigma, fit from T_REF), then
the fitted rate and the ratio of the window's last-100 to first-100 mean of E_turb for each flagged check (every 200).
Last part: for the streamer runs P04B09-T2-k8 and P00B11-T2-k8 (if given), the "decaying" verdicts with the dBx guard
switched off in process (DBX_MAX = inf), single check and with persistence (decay_verdict_checked, checks every 100),
and the fitted rate per check: shows which of the guard and DECAYING_MIN_RATE protects saturated streamer runs.
Copy: flucs/zpinch_tools/subcrit/.  Usage: python subcrit_realdata_decaying.py RUN_ID ... > subcrit_realdata_decaying.txt
"""
import importlib.util, os, json, numpy as np, sys
spec = importlib.util.spec_from_file_location("campaign", os.path.expanduser("~/flucs_work/flucs/zpinch_tools/stage4a/campaign.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
C._imports()
import zpinch_runtools as zr
print(f"campaign.py: DECAYING_MIN_RATE {C.DECAYING_MIN_RATE:.4e}, BOOT_BLOCK {C.BOOT_BLOCK:g}, T_REF {C.T_REF:g}")
for r in sys.argv[1:]:
    run = os.path.expanduser(f"~/flucs_work/runs/prod4/{r}")
    cfg = json.load(open(run + "/point.json"))
    s = C.subcrit_series(run, cfg)
    w = s["t"] >= 500
    tau = zr.integrated_autocorr_time(np.log(s["E_turb"][w]))
    out = []
    for te in range(500, int(s["t"][-1]) + 1, 100):
        v, info = C.decay_verdict(s, te)
        z = info.get('trend_slope', 0) / max(info.get('trend_sigma', 1e-30), 1e-30)
        sg = ('g' if info.get('trend_dbx_max', 0) >= C.DBX_MAX else 'r') if z < -C.DECAYING_NSIG else '.'
        out.append(f"{te}:{'D' if v=='decayed' else 'd' if v else sg}{z:+.1f}")
    print(f"{r}: tau_int(ln E_turb) {tau:.1f} R/vA, <dbx> {s['dbx'][w].mean():.2f}, frac dbx<0.5 {np.mean(s['dbx'][w]<0.5):.2f}")
    print("   " + " ".join(out))
for r in sys.argv[1:]:
    run = os.path.expanduser(f"~/flucs_work/runs/prod4/{r}")
    s = C.subcrit_series(run, json.load(open(run + "/point.json")))
    t, e = s["t"], s["E_turb"]
    m = lambda a, b: e[(t >= a) & (t < b)].mean()
    print(f"{r}: <E_turb> per 100: " + " ".join(f"{m(a, a+100):.0f}" for a in range(100, int(t[-1]), 100)))
    for te in range(600, int(t[-1]) + 1, 200):
        v, info = C.decay_verdict(s, te)
        if v: print(f"   t_end {te}: {v}, rate {info['rate']:.2e}/R/vA, last100/first100 of window {m(te-100, te)/m(te-500, te-400):.2f}")
guarded = C.DBX_MAX
C.DBX_MAX = np.inf
print(f"dBx guard OFF (DBX_MAX = inf, in process), DECAYING_MIN_RATE {C.DECAYING_MIN_RATE:.4e} kept: per check "
      f"single / persistent verdict (. none, d decaying), fitted rate -slope, slope/sigma")
for r in [x for x in sys.argv[1:] if x in ("P04B09-T2-k8", "P00B11-T2-k8")]:
    run = os.path.expanduser(f"~/flucs_work/runs/prod4/{r}")
    s = C.subcrit_series(run, json.load(open(run + "/point.json")))
    checks = list(range(100, int(s["t"][-1]) + 1, 100))
    out, n1, n2 = [], 0, 0
    for i, te in enumerate(checks):
        if te < 500:
            continue
        v1, info = C.decay_verdict(s, te)
        v2 = C.decay_verdict_checked(s, checks[:i + 1])[0]
        n1 += v1 == "decaying"
        n2 += v2 == "decaying"
        z = info["trend_slope"] / info["trend_sigma"]
        out.append(f"{te}:{'d' if v1 == 'decaying' else '.'}{'d' if v2 == 'decaying' else '.'}"
                   f"({-info['trend_slope']:.1e},{z:+.1f})")
    print(f"{r} (guard off): {n1} single-check / {n2} persistent 'decaying' of {len(out)} checks")
    for k in range(0, len(out), 5):
        print("   " + " ".join(out[k:k + 5]))
C.DBX_MAX = guarded
