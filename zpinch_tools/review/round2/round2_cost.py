#!/usr/bin/env python3
"""
Cost, disk and makespan of round 2 of the subcritical runs (tasks/pilot_fixes_and_round2_task.md Part 2). Read-only.
Steps per 100 R/vA and FLUCS ms/step from the pilot's chain.log (median per tier and GPU; T2 steps of the same physics:
see STEPS below); overhead per segment (state checks, file handling, decay check, which reads all segments so far) = wall time
between segment starts - FLUCS time, linear fit in the number of segments. A100 = the same steps at the A100's ms/step.
    python round2_cost.py [--workers h200:3,a100:1] [--du GiB] > round2_cost.txt
"""
import datetime
import heapq
import itertools
import json
import os
import re
import sys

import numpy as np

P = os.path.expanduser("~/flucs_work/runs/subcrit_pilot")
HOST = {"sondhigpu": "h200", "gpu08": "a100"}
G = 2.0 ** 30


def arg(n, d):
    return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d


def chain(run):
    """[(nominal end, steps, FLUCS s, wall s or nan, gpu)] of the validated segments."""
    host = {x.split()[1]: x.split()[3] for x in open(f"{P}/{run}/flucs_git.txt") if len(x.split()) > 3}
    st, out = {}, {}
    for ln in open(f"{P}/{run}/chain.log", errors="replace"):
        m = re.match(r"== start (t\d{4,5}) (.+?) \(from t", ln)
        if m:
            st[m[1]] = datetime.datetime.strptime(m[2].strip(), "%a %d %b %H:%M:%S %Z %Y")
        m = re.match(r"== exit 0 (t\d{4,5}) .*given in (.*?) \((\d+) steps\)", ln)
        if m:
            s = sum(float(a) * dict(h=3600, m=60, s=1)[b[0]] for a, b in re.findall(r"([\d.]+) (hour|minute|second)", m[2]))
            out[m[1]] = (int(m[3]), s)
    k, r = sorted(out, key=lambda x: int(x[1:])), []
    for a, b in itertools.zip_longest(k, k[1:]):
        w = (st[b] - st[a]).total_seconds() if b and b in st and int(b[1:]) == int(a[1:]) + 100 else np.nan
        r.append((int(a[1:]), *out[a], w if w < 5 * out[a][1] + 600 else np.nan, HOST.get(host.get(a), "?")))
    return r


runs = sorted(d for d in os.listdir(P) if os.path.exists(f"{P}/{d}/point.json"))
D = {r: chain(r) for r in runs}
tier = {r: json.load(open(f"{P}/{r}/point.json"))["tier"] for r in runs}
MS = {}
for t in ("T1", "T2"):
    for g in ("h200", "a100"):
        x = [1e3 * s / n for r in runs if tier[r] == t for _, n, s, _, h in D[r] if h == g]
        MS[t, g] = np.median(x) if x else np.nan
sp = {tuple(x.split()[:2]): float(x.split()[2]) for x in open(os.path.expanduser("~/flucs_work/runs/stage4a/speed.txt"))
      if x.strip() and x[0] != "#"}
if not np.isfinite(MS["T2", "a100"]):
    MS["T2", "a100"] = MS["T2", "h200"] * sp["T2", "a100"] / sp["T2", "h200"]
OV = {}
for t in ("T1", "T2"):
    x = np.array([(e / 100.0, w - s) for r in runs if tier[r] == t for e, _, s, w, h in D[r] if np.isfinite(w) and w > s])
    OV[t] = np.polyfit(x[:, 0], x[:, 1], 1)
print("# FLUCS ms/step (median over segments): " + ", ".join(f"{t} {g} {v:.1f}" for (t, g), v in MS.items()))
print("# overhead s per segment: " + ", ".join(f"{t} {v[1]:.0f} + {v[0]:.2f} x (number of segments)" for t, v in OV.items()))


def steps(r, a, b):
    return float(np.mean([n for e, n, *_ in D[r] if a < e <= b]))


T1K, T2K = "K-P04B05-E1-T1", "K-P04B05-E1-T2"
f12 = steps(T2K, 500, 1300) / steps(T1K, 3500, 10000)
print(f"# steps per 100 R/vA: {T1K} 0-5000 {steps(T1K, 0, 5000):.0f}, 9000-10000 {steps(T1K, 9000, 10000):.0f}; {T2K} 500-1300 (alive) "
      f"{steps(T2K, 500, 1300):.0f}, 0-5000 {steps(T2K, 0, 5000):.0f}")
print(f"#   L04-B05-T1 (1P, kb 0.2) 9000-10000 {steps('L04-B05-T1', 9000, 10000):.0f}; L04-B06-T1 (2P, kb 0.28) 9000-10000 "
      f"{steps('L04-B06-T1', 9000, 10000):.0f}, 0-10000 {steps('L04-B06-T1', 0, 10000):.0f}")
# (id, tier, t0, t1, steps per 100, MB per 100 from, extra GB [states], note)
J = [("L04-B03-T1", "T1", 10000, 12000, steps("L04-B03-T1", 9000, 10000), 0.0, "its last 1000"),
     ("K-P04B03-E1-T1", "T1", 10000, 14000, steps("K-P04B03-E1-T1", 9000, 10000), 0.0, "its last 1000"),
     ("L04-B01-T1", "T1", 10000, 14000, steps("L04-B01-T1", 9000, 10000), 0.0, "its last 1000"),
     ("L04-B00-T1", "T1", 10000, 14000, steps("L04-B00-T1", 9000, 10000), 0.0, "its last 1000"),
     ("K-P04B05-E1p-T1", "T1", 0, 5000, steps(T1K, 0, 5000), 0.080, f"{T1K} 0-5000"),
     ("K-P04B05-E1p-T2", "T2", 0, 5000, steps(T1K, 0, 5000), 0.159, f"{T1K} 0-5000 (stays alive; less if it dies)"),
     ("C-P04B05-1P-T2", "T2", 0, 5000, steps(T1K, 9000, 10000), 0.159 + 0.080, f"{T1K} 9000-10000"),
     ("U04-B06-T1", "T1", 0, 10000, steps("L04-B06-T1", 0, 10000), 0.080 * 2, "L04-B06-T1 0-10000 (2P; at 1P fewer)")]
MB = dict(T1=15.0, T2=18.1)
print(f"{'run':18s} {'tier':4s} {'from':>6s} {'to':>6s} {'steps/100':>9s} | {'h H200':>7s} {'h A100':>7s} | {'GiB':>5s} | steps from")
C, tot = {}, np.zeros(3)
for r, t, a, b, n, x, note in J:
    k = np.arange(a / 100 + 1, b / 100 + 1)
    ov = np.sum(OV[t][1] + OV[t][0] * k)
    h = {g: (len(k) * n * MS[t, g] / 1e3 + ov) / 3600 for g in ("h200", "a100")}
    gb = ((b - a) / 100 * MB[t] * 1e6 + x * 1e9) / G
    C[r] = dict(h, tier=t)
    tot += [h["h200"], h["a100"], gb]
    print(f"{r:18s} {t:4s} {a:6d} {b:6d} {n:9.0f} | {h['h200']:7.1f} {h['a100']:7.1f} | {gb:5.2f} | {note}")
print(f"{'TOTAL':46s} | {tot[0]:7.1f} {tot[1]:7.1f} | {tot[2]:5.2f} |")
WK = [(g, int(n)) for g, n in (x.split(":") for x in arg("--workers", "h200:3,a100:1").split(","))]


def sim(order):
    """lane_worker.sh: a free worker takes the first T2 entry (rank order), else the first T1 entry; H200 workers first."""
    todo = {c: [j for j in order if C[j]["tier"] == c] for c in ("T2", "T1")}
    ws, lanes = [(0.0, g == "a100", k, g) for g, n in WK for k in range(n)], {}
    heapq.heapify(ws)
    while ws:
        t, p, k, g = heapq.heappop(ws)
        c = next((c for c in ("T2", "T1") if todo[c]), None)
        if c:
            j = todo[c].pop(0)
            lanes.setdefault(f"{g}-{k}", []).append((j, t, t + C[j][g]))
            heapq.heappush(ws, (t + C[j][g], p, k, g))
    return max(v[-1][2] for v in lanes.values()), lanes


t2 = sorted((j for j in C if C[j]["tier"] == "T2"), key=lambda j: -C[j]["h200"])
best = min(((sim(t2 + list(p))[0], t2 + list(p)) for p in itertools.permutations([j for j in C if C[j]["tier"] == "T1"])),
           key=lambda x: (round(x[0], 2), [-C[j]["h200"] for j in x[1]]))
for tag, o in (("longest first", t2 + sorted((j for j in C if C[j]["tier"] == "T1"), key=lambda j: -C[j]["h200"])),
               ("best order", best[1])):
    s, L = sim(o)
    print(f"# {tag}: {' '.join(o)}\n#   makespan {s:.1f} h ({arg('--workers', 'h200:3,a100:1')}, H200 workers start first)")
    for w, v in sorted(L.items(), reverse=True):
        print(f"#     {w}: " + ", ".join(f"{j} {a:.1f}-{b:.1f}" for j, a, b in v))
if arg("--du", None):
    u = float(arg("--du", 0))
    print(f"# disk: used now {u:.1f} + round 2 {tot[2]:.1f} = {u + tot[2]:.1f} of 150 GiB; left {150 - u - tot[2]:.1f} (reserve 5)")
