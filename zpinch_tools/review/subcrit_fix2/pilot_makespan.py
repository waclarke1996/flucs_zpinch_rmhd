#!/usr/bin/env python3
"""
Makespan of the pilot reopen to t_end = 1e4 for workers h200:3, a100:1 (task tasks/subcrit_rules_fix2_task.md section 4).
Costs per run: the table of ../stageA_fixes/pilot_cost_disk.txt (measured 2026-12-15; the pilot has not changed since).
Policy = lane_worker.sh: a free worker claims the first entry (rank order) of todo/T2, then of todo/T1, whatever its GPU.
    python pilot_makespan.py [--workers h200:3,a100:1] [--out FILE]
Cases: rank order (longest first by H200 hours; the old names) x which workers start first; and a rank order found by a
local search for the smallest mean makespan when every cost is off by a random 10 % (so it does not rest on exact timings;
H200 workers first). The last columns: mean and 90th percentile of the makespan over 400 other such random cost sets.
"""
import heapq
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


jobs = []
for ln in open(os.path.join(HERE, "..", "stageA_fixes", "pilot_cost_disk.txt")):
    w = ln.split("|")
    if len(w) > 3 and w[0].split() and w[0].split()[0][:2] in ("K-", "L0"):
        a = w[0].split()
        h = w[1].split()
        jobs.append(dict(id=a[0], tier=a[1], h200=float(h[0]), a100=float(h[1])))
assert len(jobs) == 14
WK = [(g, int(n)) for g, n in (x.split(":") for x in arg("--workers", "h200:3,a100:1").split(","))]


def sim(order, first, f=None):
    """order = runs in rank order; first = GPU type whose workers claim first at t = 0; f = {run: cost factor}."""
    todo = {c: [j for j in order if j["tier"] == c] for c in ("T2", "T1")}
    ws = sorted(((0.0, 0 if g == first else 1, k, g) for g, n in WK for k in range(n)))
    heapq.heapify(ws)
    lanes, span = {}, 0.0
    while ws:
        t, p, k, g = heapq.heappop(ws)
        c = next((c for c in ("T2", "T1") if todo[c]), None)
        if c is None:
            continue
        j = todo[c].pop(0)
        d = j[g] * (f[j["id"]] if f else 1.0)
        lanes.setdefault((g, k), []).append((j["id"], t, t + d))
        span = max(span, t + d)
        heapq.heappush(ws, (t + d, p, k, g))
    return span, lanes


L = [f"# pilot reopen to t_end 1e4: makespan for workers {arg('--workers', 'h200:3,a100:1')} (extensions: none, --cap 10000)"]
tot = {g: sum(j[g] for j in jobs) for g in ("h200", "a100")}
rate = sum(n * (1.0 if g == "h200" else tot["h200"] / tot["a100"]) for g, n in WK)
L.append(f"# work {tot['h200']:.1f} GPU-h on H200 ({tot['a100']:.1f} on A100); bounds: all workers busy {tot['h200'] / rate:.1f} h, "
         f"longest run on an H200 {max(j['h200'] for j in jobs):.1f} h")
lpt = sorted(jobs, key=lambda j: -j["h200"])
name = sorted(jobs, key=lambda j: ("00_" if j["id"].startswith("L") else "10_") + j["id"])
res = []
for tag, o in (("longest first (--queue-rank 1)", lpt), ("old ranks (name order)", name)):
    for first in ("h200", "a100"):
        res.append((f"{tag}, {first.upper()} workers start first", *sim(o, first)))
rng = random.Random(1)


def factors(n):
    return [{j["id"]: max(0.5, rng.gauss(1.0, 0.1)) for j in jobs} for _ in range(n)]


train, test = factors(40), factors(400)


def mean_span(order):
    return sum(sim(order, "h200", f)[0] for f in train) / len(train)


best = (mean_span(lpt), lpt)
for r in range(12):
    cur = list(lpt) if r == 0 else rng.sample(lpt, len(lpt))
    c = mean_span(cur)
    for _ in range(700):
        i, k = rng.sample(range(14), 2)
        cur[i], cur[k] = cur[k], cur[i]
        n = mean_span(cur)
        if n <= c:
            c = n
        else:
            cur[i], cur[k] = cur[k], cur[i]
    if c < best[0] - 1e-9:
        best = (c, list(cur))
res.append(("searched order, H200 workers start first", *sim(best[1], "h200")))
orders = [lpt, lpt, name, name, best[1]]
L.append(f"{'case':58s} {'hours':>6s} {'days':>5s} | {'mean':>5s} {'p90':>5s} (costs +-10 %) | a100 gets first")
for (tag, span, lanes), o in zip(res, orders):
    ms = sorted(sim(o, "a100" if "A100" in tag else "h200", f)[0] for f in test)
    L.append(f"{tag:58s} {span:6.1f} {span / 24:5.2f} | {sum(ms) / len(ms):5.1f} {ms[int(0.9 * len(ms))]:5.1f} {'':14s} | "
             f"{lanes[('a100', 0)][0][0]}")
for tag, span, lanes in (res[0], res[-1]):
    L.append(f"# {tag}:")
    for (g, k), v in sorted(lanes.items(), reverse=True):
        L.append(f"#    {g}-{k}: " + ", ".join(f"{i} {a:.1f}-{b:.1f}" for i, a, b in v))
L.append("# rank order, longest first: " + " ".join(j["id"] for j in lpt))
L.append("# rank order, searched:      " + " ".join(j["id"] for j in best[1]))
txt = "\n".join(L)
print(txt)
if arg("--out", None):
    open(arg("--out", None), "w").write(txt + "\n")
