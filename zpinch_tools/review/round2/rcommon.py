"""Shared helpers of the round-2 analysis (read-only on the runs: Stage A caches and numbers.json)."""
import json
import os
import sys

import numpy as np

HOME = os.path.expanduser("~/flucs_work")
PILOT = f"{HOME}/runs/subcrit_pilot"
AN = f"{HOME}/runs/analysis"
OUT = f"{HOME}/runs/review/round2"
OLD = f"{OUT}/stageA_before_round2"      # Stage A outputs of 2026-12-17 04:04 (t = 1e4, before round 2), caches excluded
for p in (f"{HOME}/runs/tools", f"{HOME}/runs/stage4a", f"{HOME}/reference/curvy3d", f"{HOME}/flucs-dev/src",
          f"{HOME}/flucs-dev/zpinch_tools/analysis"):
    sys.path.insert(0, p)
import stationarity as st          # noqa: E402

RUNS = ["U04-B06-T1", "C-P04B05-1P-T2", "K-P04B05-E1p-T2", "L04-B03-T1", "K-P04B03-E1-T1", "L04-B01-T1", "L04-B00-T1"]
NEW = {"U04-B06-T1", "C-P04B05-1P-T2", "K-P04B05-E1p-T2"}     # no previous end


def load(rid, camp="subcrit_pilot"):
    with np.load(f"{AN}/{camp}/{rid}/cache/stageA.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def point(rid):
    return json.load(open(f"{PILOT}/{rid}/point.json"))


def nums(rid, old=False):
    return json.load(open(f"{OLD if old else AN + '/subcrit_pilot'}/{rid}/numbers.json"))


def med50(t, x):
    return st.running_median(t, x, 50.0)


def wmean(t, x, a, b):
    """Plain mean of the records in [a, b) (records are on a uniform 1-R/vA grid in t1)."""
    m = (t >= a) & (t < b)
    return float(np.mean(x[m])) if m.any() else float("nan")


def mean_err(t, x, a, b):
    """(mean, error) of x over [a, b] on the 0.1 statistics grid (zp_analysis.stats, zpinch_runtools.mean_and_error)."""
    from zp_analysis import stats
    tg = stats.grid(a, b)
    m, e = stats.mean_err(stats.on_grid(tg, t, x))[:2]
    return float(m), float(e)


def profiles(D, n=256):
    """time-averaged streamer-frame profiles <B>(y), <upar>(y) over the run's outcome window (cache avg_al; Stage A's own
    reconstruction defs.profile) on n points."""
    from zp_analysis import defs
    y, pB = defs.profile(D["avg_al"][4], D["ky"], n, 2 * np.pi)
    _, pu = defs.profile(D["avg_al"][3], D["ky"], n, 2 * np.pi)
    return y, pB, pu


SERIES = {"Q/Q_MHD": lambda d: (d["t0"], d["Q"]), "E_turb": lambda d: (d["t1"], d["E_turb"]),
          "max_y dBx": lambda d: (d["t1"], d["dbx_max"]), "-min_y dBx": lambda d: (d["t1"], -d["dbx_min"]),
          "2|c1(B)|": lambda d: (d["t1"], 2 * np.abs(d["c_B"][:, 0])), "2|c2(B)|": lambda d: (d["t1"], 2 * np.abs(d["c_B"][:, 1])),
          "2|c3(B)|": lambda d: (d["t1"], 2 * np.abs(d["c_B"][:, 2])), "E_xline": lambda d: (d["t1"], d["E_xline"])}
