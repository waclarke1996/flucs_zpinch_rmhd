"""Shared helpers of the pilot t = 1e4 analysis (read-only on the runs: Stage A caches and numbers.json)."""
import glob
import json
import os
import sys

import numpy as np

HOME = os.path.expanduser("~/flucs_work")
PILOT = f"{HOME}/runs/subcrit_pilot"
AN = f"{HOME}/runs/analysis"
OUT = f"{HOME}/runs/review/pilot_1e4"
OLD = f"{OUT}/stageA_before_1e4"          # Stage A outputs at the previous ends (2026-12-15 00:04, before the reopen)
for p in (f"{HOME}/runs/tools", f"{HOME}/runs/stage4a", f"{HOME}/reference/curvy3d", f"{HOME}/flucs/src"):
    sys.path.insert(0, p)
import stationarity as st          # noqa: E402

RUNS = [f"L04-B{i:02d}-T1" for i in range(8, -1, -1)] + ["K-P04B03-E1-T1", "K-P04B03-E03-T1", "K-P04B05-E1-T1",
                                                        "K-P04B05-E03-T1", "K-P04B05-E1-T2"]


def load(rid, camp="subcrit_pilot"):
    with np.load(f"{AN}/{camp}/{rid}/cache/stageA.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def point(rid):
    return json.load(open(f"{PILOT}/{rid}/point.json"))


def nums(rid, old=False):
    return json.load(open(f"{OLD if old else AN + '/subcrit_pilot'}/{rid}/numbers.json"))


def med50(t, x):
    return st.running_median(t, x, 50.0)


def runs_of(camp):
    return sorted(os.path.basename(os.path.dirname(os.path.dirname(p)))
                  for p in glob.glob(f"{AN}/{camp}/*/cache/stageA.npz"))
