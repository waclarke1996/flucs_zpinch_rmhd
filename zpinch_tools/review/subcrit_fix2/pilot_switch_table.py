#!/usr/bin/env python3
"""
Switch test of the subcritical rules on the pilot runs (runs/subcrit_pilot), "stationarity-1" vs the current values
(task tasks/subcrit_rules_fix2_task.md section 2.3), over each run's current A8 window. Read-only.
    python pilot_switch_table.py [--tools DIR] [--out FILE]     DIR = folder of stationarity.py (default runs/tools)
The window does not depend on the switch values (MSER start, t_stat_min), so it is the same for both.
"""
import glob
import json
import os
import sys

import numpy as np

W = os.path.expanduser("~/flucs_work")


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


sys.path.insert(0, os.path.join(W, "runs", "stage4a"))
import campaign  # noqa: E402

campaign._imports()
sys.path.insert(0, arg("--tools", os.path.join(W, "runs", "tools")))
import stationarity as st  # noqa: E402

N = {k: st.RULES[k] for k in ("switch_level", "min_dwell", "turn_hold", "min_legs", "min_switches")}
L = [f"# switch test on the pilot's current A8 windows: old = stationarity-1 (leg > 0.5, 1 leg = intermittent), new = "
     f"{st.RULES_VERSION}", "# new values: " + ", ".join(f"{k} {v:g}" for k, v in N.items()),
     f"{'run':16s} {'window':>13s} {'length':>6s} {'range':>6s} | {'old: n':>6s} {'interm.':>7s} {'test':>5s} | {'new: n':>6s} "
     f"{'interm.':>7s} {'test':>5s} | failing tests under the new rules"]
tot = [0, 0]
for p in sorted(glob.glob(os.path.join(W, "runs", "subcrit_pilot", "*", "point.json"))):
    run, cfg = os.path.dirname(p), json.load(open(p))
    sr = campaign.subcrit_series(run, cfg)
    r = st.assess_subcrit(sr, cfg["subcrit"]["t_stat_min"])
    w0, w1 = r["window"]
    o, n = st.switch_count(sr["t"], sr["dbx"], w0, w1, st.RULES_1), r["tests"]["switches"]
    assert o["range"] == n["range"]
    tot[0] += o["intermittent"]
    tot[1] += n["intermittent"]
    yn = lambda b: "yes" if b else "no"      # noqa: E731
    pf = lambda b: "pass" if b else "FAIL"   # noqa: E731
    L.append(f"{cfg['run_id']:16s} {f'{w0:.0f}-{w1:.0f}':>13s} {w1 - w0:6.0f} {n['range']:6.2f} | {o['switches']:6d} "
             f"{yn(o['intermittent']):>7s} {pf(o['ok']):>5s} | {n['switches']:6d} {yn(n['intermittent']):>7s} "
             f"{pf(n['ok']):>5s} | {', '.join(r['failing']) or 'none: settled'}")
L.append(f"# intermittent: {tot[0]} of {len(L) - 3} runs under the old values, {tot[1]} under the new ones; range = max - min "
         "of the 50-R/vA running median of max_y dBx in the window")
txt = "\n".join(L)
print(txt)
if arg("--out", None):
    open(arg("--out", None), "w").write(txt + "\n")
