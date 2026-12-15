#!/usr/bin/env python3
"""
Stage A numbers before (runs/analysis/_before_fixes_20261214, DEFS A.1) vs after the 2026-12-14 fixes (DEFS A.2):
every leaf of numbers.json compared; prints per key family what changed (max relative change, runs affected).
    python compare_before_after.py [--out FILE]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

A = os.path.expanduser("~/flucs_work/runs/analysis")
B = os.path.join(A, "_before_fixes_20261214")


def leaves(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{pre}.{k}" if pre else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{pre}[{i}]")
    else:
        yield pre, x


def fam(key):
    k = key.split("[")[0]
    p = k.split(".")
    return ".".join(p[:3]) if p[0] == "numbers" else ".".join(p[:2])


def main():
    out = []
    ch = defaultdict(lambda: [0.0, set(), 0])          # family -> [max rel change, runs, n leaves changed]
    new = defaultdict(set)
    gone = defaultdict(set)
    for camp in ("prod4", "subcrit_pilot"):
        for f in sorted(glob.glob(os.path.join(B, camp, "*", "numbers.json"))):
            rid = os.path.basename(os.path.dirname(f))
            g = os.path.join(A, camp, rid, "numbers.json")
            old = dict(leaves(json.load(open(f))))
            cur = dict(leaves(json.load(open(g))))
            for k in cur.keys() - old.keys():
                new[fam(k)].add(rid)
            for k in old.keys() - cur.keys():
                gone[fam(k)].add(rid)
            for k in old.keys() & cur.keys():
                a, b = old[k], cur[k]
                if a == b:
                    continue
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                    r = abs(b - a) / max(abs(a), 1e-300)
                else:
                    r = np.inf
                c = ch[fam(k)]
                c[0] = max(c[0], r)
                c[1].add(rid)
                c[2] += 1
    out.append("CHANGED (family: max rel change, leaves changed, runs)")
    for k in sorted(ch):
        c = ch[k]
        out.append(f"  {k:55s} {c[0]:.3g}  {c[2]:5d}  {len(c[1]):3d} runs")
    out.append("NEW keys (family: runs)")
    for k in sorted(new):
        out.append(f"  {k:55s} {len(new[k])} runs")
    out.append("REMOVED keys")
    for k in sorted(gone):
        out.append(f"  {k:55s} {len(gone[k])} runs")
    # A6 coefficient errors: ratio after / before
    rat = []
    for camp in ("prod4", "subcrit_pilot"):
        for f in sorted(glob.glob(os.path.join(B, camp, "*", "numbers.json"))):
            rid = os.path.basename(os.path.dirname(f))
            o = json.load(open(f))["numbers"]
            n = json.load(open(os.path.join(A, camp, rid, "numbers.json")))["numbers"]
            if "A6_coeffs_B" not in o:
                continue
            se_o = np.array(o["A6_coeffs_B"]["a_se"][:4] + o["A6_coeffs_B"]["b_se"][:4], float)
            se_n = np.array(n["A6_coeffs_B"]["a_se"][:4] + n["A6_coeffs_B"]["b_se"][:4], float)
            r = se_n / se_o
            bl = n["A6_se_block"]
            rat.append((camp, rid, bl["value"], bl["n_blocks"], bl.get("tau_int_c1"), float(np.nanmedian(r)),
                        float(np.nanmax(r)), bl["few_blocks"]))
    out.append("A6 errors of B a_k, b_k (k = 1..4): after / before (median, max); block length, n_blocks, tau_int |c1|^2")
    for camp, rid, bl, nb, tau, med, mx, few in rat:
        out.append(f"  {camp:13s} {rid:18s} block {bl:7.1f}  n_blocks {nb:3d}{' FEW' if few else '    '}  tau1 "
                   f"{tau if tau is not None else float('nan'):6.1f}  ratio median {med:5.2f} max {mx:5.2f}")
    txt = "\n".join(out)
    print(txt)
    if "--out" in sys.argv:
        open(sys.argv[sys.argv.index("--out") + 1], "w").write(txt + "\n")


if __name__ == "__main__":
    main()
