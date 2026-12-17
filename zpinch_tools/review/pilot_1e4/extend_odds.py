#!/usr/bin/env python3
"""Section 5: would +2000 / +4000 R/vA settle each not-settled run? Nothing is submitted; the runs are only read.
Synthetic continuation: the run's own series (Q, max_y dBx, |c_1(B)|^2) + resampled joint blocks of BLK R/vA from the
second half of its A8 window, judged by stationarity.assess_subcrit with the run's frozen rules, NSIM seeds. Two cases:
  S  the second half of the window repeats (stationary from here on);
  T  the same + the linear trend of each series over the whole A8 window goes on.
The fractions are conditional on these models, not forecasts. Cost: last 5 segments on H200 (chain.log), other runs: their
steps x the H200 ms/step of the tier; disk per 100 R/vA from the last 5 segments' output files."""
import importlib.util
import os

import numpy as np

from pcommon import HOME, OUT, PILOT, RUNS, load, nums, point, st

BLK, NSIM = 1000.0, 60
spec = importlib.util.spec_from_file_location("pcd", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stageA_fixes",
                                                                 "pilot_cost_disk.py"))
pcd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcd)


def series(D):
    return dict(t0d=D["t0"], q=D["Q"], t=D["t1"], dbx=D["dbx_max"], dbx1sq=D["dbx1sq"])


def extended(sr, w, add, rng, trend):
    w0, w1 = w
    half = 0.5 * (w0 + w1)
    nb = int(np.ceil(add / BLK))
    starts = rng.uniform(half, w1 - BLK, nb)
    out = {}
    for tk, keys in (("t0d", ("q",)), ("t", ("dbx", "dbx1sq"))):
        t = sr[tk]
        dt = float(np.median(np.diff(t)))
        tn = t[-1] + dt * np.arange(1, int(round(add / dt)) + 1)
        j = np.minimum(((tn - t[-1] - 1e-9) // BLK).astype(int), nb - 1)
        src = starts[j] + (tn - t[-1]) - j * BLK
        m = (t >= w0) & (t <= w1)
        for k in keys:
            y = np.interp(src, t, sr[k])
            if trend:
                s = np.polyfit(t[m], sr[k][m], 1)[0]
                y = y + s * (tn - src)
            out[k] = np.concatenate([sr[k], np.maximum(y, 1e-12) if k == "dbx1sq" else y])
        out[tk] = np.concatenate([t, tn])
    return out


def cost():
    """per run: (steps/seg, overhead s/seg, gpu of the last 5, MB/100, state GB)"""
    res, ms = {}, {}
    for r in RUNS:
        run = f"{PILOT}/{r}"
        S = [s for s in pcd.segs(run) if os.path.exists(f"{run}/{s}/SEG_OK")]
        ch = pcd.parse_chain(run)
        host = [ln.split()[3] for ln in open(f"{run}/flucs_git.txt")][-5:]
        gpu = pcd.HOST[max(set(host), key=host.count)]
        txt = open(f"{run}/chain.log", errors="replace").read()
        import re
        fl = []
        for s in S[-5:]:
            m = re.findall(rf"== exit 0 {s} .*given in (?:(\d+) hours?, )?(?:(\d+) minutes?, )?(\d+) seconds? \((\d+) steps\)", txt)
            h, mi, se, n = m[-1]
            fl.append((int(h or 0) * 3600 + int(mi or 0) * 60 + int(se), int(n)))
        fl = np.array(fl, float)
        wall = [(ch[b]["start"] - ch[a]["start"]).total_seconds() for a, b in zip(S[-6:-1], S[-5:])]
        over = np.mean(wall) - np.mean(fl[:, 0])
        mb = np.mean([sum(os.path.getsize(f"{run}/{s}/output.{f}.nc") for f in pcd.FILES) for s in S[-5:]]) / 1e6
        tier = point(r)["tier"]
        ms.setdefault((tier, gpu), []).append(1e3 * fl[:, 0].sum() / fl[:, 1].sum())
        res[r] = dict(tier=tier, gpu=gpu, steps=fl[:, 1].mean(), over=over, mb=mb,
                      state=os.path.getsize(f"{run}/{S[-1]}/state.nc") / 1e9)
    med = {k: float(np.median(v)) for k, v in ms.items()}
    print("ms/step:", {f"{a} {b}": round(v, 2) for (a, b), v in med.items()})
    for r, c in res.items():
        c["h_per_1000"] = 10 * (c["steps"] * med[(c["tier"], "h200")] / 1e3 + c["over"]) / 3600
    return res


def main():
    C = cost()
    rows = ["run,outcome,failing,tau_Q,tau_c1,window,H200_h_+2000,H200_h_+4000,GB_+2000,GB_+4000,"
            "S_+2000,S_+4000,T_+2000,T_+4000"]
    tot = 0.0
    for r in RUNS:
        N = nums(r)
        a8 = N["numbers"]["A8"]
        c = C[r]
        odds = []
        if not a8["settled"]:
            D = load(r)
            sr = series(D)
            p = point(r)["subcrit"]
            for trend in (False, True):
                for add in (2000.0, 4000.0):
                    rng = np.random.default_rng(1)
                    ok, why = 0, {}
                    for _ in range(NSIM):
                        res = st.assess_subcrit(extended(sr, a8["window"], add, rng, trend), p["t_stat_min"], p["params"], p["rules"])
                        ok += res["settled"]
                        for k in res["failing"]:
                            why[k] = why.get(k, 0) + 1
                    odds.append(ok / NSIM)
                    print(f"{r} {'T' if trend else 'S'} +{add:g}: settled {ok}/{NSIM}; failing {why}", flush=True)
        else:
            odds = ["settled"] * 4
        T = a8["tests"]["memory"]
        rows.append(f"{r},{point(r)['outcome']['verdict']},{'+'.join(a8['failing']) or '-'},{T['tau_Q']:.0f},{T['tau_c1']:.0f},"
                    f"{a8['length']:.0f},{2 * c['h_per_1000']:.1f},{4 * c['h_per_1000']:.1f},{c['mb'] * 20 / 1e3:.2f},"
                    f"{c['mb'] * 40 / 1e3:.2f}," + ",".join(f"{x:.2f}" if isinstance(x, float) else x for x in odds))
    open(f"{OUT}/extend_odds.csv", "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
