#!/usr/bin/env python3
"""
Cost and disk of reopening runs/subcrit_pilot to t_end = 1e4 (and to the 3e4 cap) under the subcritical rules
"stationarity-1" (task 2026-12-14 section 5). Read-only.

Wall time: the last NSEG validated segments of each run, from chain.log ("== start tNNNN <date>" of consecutive
segments: the segment's FLUCS time plus validation / state handling / check-decay) and the FLUCS step counts
("(N steps)"); GPU type of those segments from flucs_git.txt (sondhigpu = H200, gpu08 = A100). The other GPU type:
the same steps x the pilot's measured ms/step of that tier and GPU (median over runs; T2 on A100 not measured in the
pilot: runs/stage4a/speed.txt ratio a100/h200) + the same per-segment overhead.
Overhead growth: check-decay reads every segment's 0d / 1d after each segment; measured time of
campaign.subcrit_series on runs of 15 / 43 / 50 segments -> linear in the number of segments; summed over the checks.
Disk: the nine output files (0d 1d maps kpar slices kyt kytavg shells kyenv) of the last NSEG segments, per 100 R/vA;
state.nc of the last segment (one per run kept; two during a segment).
    python pilot_cost_disk.py [--out FILE]
"""
import datetime
import glob
import json
import os
import re
import sys
import time

import numpy as np

PILOT = os.path.expanduser("~/flucs_work/runs/subcrit_pilot")
NSEG = 5
FILES = ("0d", "1d", "maps", "kpar", "slices", "kyt", "kytavg", "shells", "kyenv")
HOST = {"sondhigpu": "h200", "gpu08": "a100"}
SPEED = {}
for ln in open(os.path.expanduser("~/flucs_work/runs/stage4a/speed.txt")):
    if ln.strip() and not ln.startswith("#"):
        t, g, ms = ln.split()[:3]
        SPEED[(t, g)] = float(ms)
T_TARGET, T_CAP, EXT = 1.0e4, 3.0e4, 2000.0


def segs(run):
    return sorted((d for d in os.listdir(run) if re.fullmatch(r"t\d{4,5}", d)), key=lambda d: int(d[1:]))


def parse_chain(run):
    """{seg: (start datetime, steps)} from chain.log (last occurrence)."""
    out = {}
    pat_s = re.compile(r"^== start (t\d{4,5}) (.+?) \(from t = ")
    pat_e = re.compile(r"^== exit 0 (t\d{4,5}) .*\((\d+) steps\)")
    for ln in open(os.path.join(run, "chain.log"), errors="replace"):
        m = pat_s.match(ln)
        if m:
            out.setdefault(m.group(1), {})["start"] = datetime.datetime.strptime(m.group(2).strip(), "%a %d %b %H:%M:%S %Z %Y")
        m = pat_e.match(ln)
        if m:
            out.setdefault(m.group(1), {})["steps"] = int(m.group(2))
    return out


def main():
    sys.path.insert(0, os.path.expanduser("~/flucs_work/runs/stage4a"))
    import campaign
    rows = []
    for run in sorted(glob.glob(os.path.join(PILOT, "*", "point.json"))):
        run = os.path.dirname(run)
        cfg = json.load(open(os.path.join(run, "point.json")))
        S = [s for s in segs(run) if os.path.exists(os.path.join(run, s, "SEG_OK"))]
        ch = parse_chain(run)
        host = [ln.split()[3] for ln in open(os.path.join(run, "flucs_git.txt"))][-NSEG:]
        gpu = HOST[max(set(host), key=host.count)]
        walls, steps = [], []
        for a, b in zip(S[-NSEG - 1:-1], S[-NSEG:]):
            if "start" in ch.get(a, {}) and "start" in ch.get(b, {}):
                walls.append((ch[b]["start"] - ch[a]["start"]).total_seconds())
                steps.append(ch[a]["steps"])
        flucs_s = []          # FLUCS-only seconds per segment ("given in X minutes, Y seconds")
        for s in S[-NSEG:]:
            txt = open(os.path.join(run, "chain.log"), errors="replace").read()
            m = re.findall(rf"== exit 0 {s} .*given in (?:(\d+) hours?, )?(\d+) minutes?, (\d+) seconds? \((\d+) steps\)", txt)
            if m:
                h, mi, se, n = m[-1]
                flucs_s.append((int(h or 0) * 3600 + int(mi) * 60 + int(se), int(n)))
        fl = np.array(flucs_s, float)
        ms_step = 1e3 * fl[:, 0].sum() / fl[:, 1].sum()
        wall = float(np.mean(walls))                        # s per 100-R/vA segment (start to next start)
        over = wall - float(np.mean(fl[:, 0]))              # s per segment outside FLUCS
        st_seg = float(np.mean(fl[:, 1]))                   # steps per segment
        size = {f: np.mean([os.path.getsize(os.path.join(run, s, f"output.{f}.nc")) for s in S[-NSEG:]
                            if os.path.exists(os.path.join(run, s, f"output.{f}.nc"))]) / 1e9 for f in FILES}
        state = os.path.getsize(os.path.join(run, S[-1], "state.nc")) / 1e9
        rows.append(dict(run_id=cfg["run_id"], tier=cfg["tier"], t_end=float(int(S[-1][1:])), gpu=gpu, wall=wall,
                         over=over, ms_step=ms_step, steps=st_seg, size=size, state=state, nseg=len(S),
                         seg=cfg["seg"]))
    # measured ms/step per (tier, gpu) in the pilot
    meas = {}
    for r in rows:
        meas.setdefault((r["tier"], r["gpu"]), []).append(r["ms_step"])
    ms = {k: float(np.median(v)) for k, v in meas.items()}

    def ms_of(tier, g):
        if (tier, g) in ms:
            return ms[(tier, g)], "pilot"
        o = "h200" if g == "a100" else "a100"
        return ms[(tier, o)] * SPEED[(tier, g)] / SPEED[(tier, o)], f"pilot {o} x speed.txt {g}/{o}"
    # check-decay overhead: subcrit_series time vs number of segments
    camp_t = []
    for rid in ("L04-B08-T1", "L04-B07-T1", "K-P04B05-E1-T1"):
        run = os.path.join(PILOT, rid)
        cfg = json.load(open(os.path.join(run, "point.json")))
        t0 = time.time()
        campaign.subcrit_series(run, cfg)
        camp_t.append((len([s for s in segs(run)]), time.time() - t0))
    n, tt = np.array(camp_t, float).T
    c_per_seg = float(np.sum(n * tt) / np.sum(n * n))       # s per segment read, fit through 0
    out = []
    out.append(f"# pilot reopen to t_end {T_TARGET:g}: cost and disk (measured {datetime.date.today()}; last {NSEG} segments "
               f"of each run)")
    out.append("# measured FLUCS ms/step (median over runs): " + ", ".join(f"{t} {g} {v:.2f}" for (t, g), v in sorted(ms.items()))
               + "; speed.txt (Nov): " + ", ".join(f"{t} {g} {v:g}" for (t, g), v in sorted(SPEED.items()) if g != "rtx"))
    out.append(f"# check-decay (campaign.subcrit_series) on the login node: " + ", ".join(f"{int(a)} segs {b:.1f} s"
               for a, b in camp_t) + f" -> {c_per_seg:.3f} s per segment read; at 100 segments {100 * c_per_seg:.0f} s "
               "per check (GPU idle while it runs)")
    hdr = (f"{'run':16s} {'tier':4s} {'t_end':>6s} {'gpu':4s} {'steps/seg':>9s} {'ms/step':>7s} {'wall/seg':>8s} "
           f"{'over':>5s} | {'h to 1e4 H200':>13s} {'A100':>6s} | {'+2000 H200':>10s} {'A100':>6s} | {'MB/100':>6s} "
           f"{'GB add 1e4':>10s} {'GB at 1e4':>9s} {'GB at 3e4':>9s} {'state GB':>8s}")
    out.append(hdr)
    tot = dict(h200=0.0, a100=0.0, e_h200=0.0, e_a100=0.0, add=0.0, at=0.0, cap=0.0, state=0.0, cur=0.0, seg_add=0)
    jobs = []
    for r in rows:
        nadd = int(round((T_TARGET - r["t_end"]) / r["seg"]))
        # check-decay overhead growth: checks at segment counts nseg+1 .. nseg+nadd, each reading all segments; the
        # measured overhead already contains a check at ~nseg segments
        extra = c_per_seg * sum(k - r["nseg"] for k in range(r["nseg"] + 1, r["nseg"] + nadd + 1))
        hrs = {}
        for g in ("h200", "a100"):
            m, src = ms_of(r["tier"], g)
            per = r["steps"] * m / 1e3 + r["over"]           # s per segment on GPU g
            hrs[g] = (nadd * per + extra) / 3600.0
            hrs["e_" + g] = (EXT / r["seg"] * per + c_per_seg * (EXT / r["seg"]) * (r["nseg"] + nadd)) / 3600.0
        per100 = sum(r["size"].values())                       # GB per segment (= per 100 R/vA)
        cur = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(PILOT, r["run_id"]))
                  for f in fs) / 1e9
        add = nadd * per100
        cap = cur + (T_CAP - r["t_end"]) / r["seg"] * per100
        out.append(f"{r['run_id']:16s} {r['tier']:4s} {r['t_end']:6.0f} {r['gpu']:4s} {r['steps']:9.0f} {r['ms_step']:7.2f} "
                   f"{r['wall']:8.0f} {r['over']:5.0f} | {hrs['h200']:13.1f} {hrs['a100']:6.1f} | {hrs['e_h200']:10.1f} "
                   f"{hrs['e_a100']:6.1f} | {1e3 * per100:6.1f} {add:10.2f} {cur + add:9.2f} {cap:9.2f} {r['state']:8.3f}")
        for k in ("h200", "a100", "e_h200", "e_a100"):
            tot[k] += hrs[k]
        tot["add"] += add
        tot["at"] += cur + add
        tot["cap"] += cap
        tot["cur"] += cur
        tot["state"] += r["state"]
        tot["seg_add"] += nadd
        jobs.append(dict(run_id=r["run_id"], tier=r["tier"], h=dict(h200=hrs["h200"], a100=hrs["a100"]),
                         rank=("00" if r["run_id"].startswith("L") else "10")))
    out.append(f"{'TOTAL':16s} {'':4s} {'':6s} {'':4s} {'':9s} {'':7s} {'':8s} {'':5s} | {tot['h200']:13.1f} "
               f"{tot['a100']:6.1f} | {tot['e_h200']:10.1f} {tot['e_a100']:6.1f} | {'':6s} {tot['add']:10.2f} "
               f"{tot['at']:9.2f} {tot['cap']:9.2f} {tot['state']:8.3f}")
    out.append(f"# segments added: {tot['seg_add']} ({100 * tot['seg_add']:.0f} R/vA); pilot now {tot['cur']:.2f} GB")
    # per-file share
    fs = {f: np.mean([r["size"][f] for r in rows if r["tier"] == "T1"]) * 1e3 for f in FILES}
    out.append("# T1 MB per 100 R/vA by file: " + ", ".join(f"{f} {v:.2f}" for f, v in fs.items()) +
               f" (sum {sum(fs.values()):.1f})")
    # worker mix h200:2, a100:1
    gpu_n = dict(h200=2, a100=1)
    classes = campaign.CLASSES

    def sim(order):
        import heapq
        todo = {c: [j for j in order if j["tier"] == c] for c in ("T1", "T2")}
        free = [(0.0, g, k) for g in gpu_n for k in range(gpu_n[g])]
        heapq.heapify(free)
        lanes = {}
        while free:
            t, g, k = heapq.heappop(free)
            j = next((todo[c].pop(0) for c in classes[g].split() if todo[c]), None)
            if j is None:
                lanes.setdefault((g, k), []).append(("end", t))
                continue
            d = j["h"][g]
            lanes.setdefault((g, k), []).append((j["run_id"], t, t + d))
            heapq.heappush(free, (t + d, g, k))
        span = max(x[1] for v in lanes.values() for x in v if x[0] == "end")
        return span, lanes
    name_order = sorted(jobs, key=lambda j: f"{j['rank']}_{j['run_id']}")
    lpt = sorted(jobs, key=lambda j: -j["h"]["h200"])
    for tag, order in (("queue name order (what lane_worker.sh does)", name_order),
                       ("longest first (ranks set by cost)", lpt)):
        span, lanes = sim(order)
        out.append(f"# workers h200:2, a100:1, {tag}: makespan {span:.1f} h = {span / 24:.2f} days (to t_end 1e4; "
                   "extensions beyond 1e4 not included)")
        for (g, k), v in sorted(lanes.items()):
            out.append(f"#    {g}-{k}: " + ", ".join(f"{x[0]} {x[1]:.0f}-{x[2]:.0f}" for x in v if x[0] != "end"))
    txt = "\n".join(out)
    print(txt)
    if "--out" in sys.argv:
        open(sys.argv[sys.argv.index("--out") + 1], "w").write(txt + "\n")


if __name__ == "__main__":
    main()
