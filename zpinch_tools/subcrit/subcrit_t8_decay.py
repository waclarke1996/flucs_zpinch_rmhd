#!/usr/bin/env python3
"""
Subcritical tooling, test 8 (CPU): decay rules and drift guard of "stationarity-3", recheck-decay, upward lines, Stage A with
decayed runs (task pilot_fixes_and_round2 1.1-1.4, 1.6, 1.7, 2026-12-18).
Usage: HOME=$(bash subcrit_mirror_home.sh DIR) CAMPAIGN_PY=<branch campaign.py> python subcrit_t8_decay.py WORK [PARTS]
(WORK must not exist; PARTS default ABCDEFG). The pilot and prod4 runs are only read. "Copies" of pilot runs are new folders with
their own point.json, FINAL, assess.log, ... and symbolic links to the output files, which no tool under test writes.

A  real data: every check of the 14 pilot and the 52 prod4 runs with DECAY_RULES: fires only in K-P04B03-E03-T1 (6100) and
   K-P04B05-E1-T2 (4400), as in runs/review/pilot_1e4/late_rule.csv; the check sequence of the chain (decay_verdict_checked)
   gives nothing before and "decayed" at that check; E_xline = Stage A's
B  synthetic series: dead before t = 500 with an undamped k_y = k_z = 0 mode (old rule: never; new: ratio rule at 300, 400);
   quiet run (Q 1e-7, steady energy), Q collapse with steady energy, energy collapse with steady Q: never; streamer left: fossil
   hold, 300 later; revival with a streamer: never; frozen values win over the module's; runs without subcrit.decay: old rules
C  recheck-decay on copies: dry run changes nothing; --apply: decayed at 6100 / 4400, n none, plateau as transient, old outcome in
   history; a settled run unchanged; second call nothing; refused: not FINAL, prod4; a relabelled run is not reopened
D  drift guard on the pilot's windows: K-P04B03-E03-T1 fails, no other verdict changes; point.json without the new keys: as before
E  line upwards in kappa_beta: every member starts from its donor's last state; edge text; no bisection at depth 0; line-make --dry-run
F  f_analyse.py: a pilot run to t10000 is read completely; prod4 output byte-identical to that of the code before
G  Stage A campaign outputs of the relabelled copies: n empty, verdict decayed, transient columns, C1-C4 with the runs as crosses
"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subcrit_common as sc  # noqa: E402

RUNS = os.path.expanduser("~/flucs_work/runs")
PILOT, PROD = os.path.join(RUNS, "subcrit_pilot"), os.path.join(RUNS, "prod4")
REPO = os.path.expanduser("~/flucs_work/flucs")
DEAD = {"K-P04B03-E03-T1": 6100, "K-P04B05-E1-T2": 4400}
SETTLED = ["L04-B08-T1", "L04-B05-T1", "L04-B04-T1", "L04-B02-T1", "K-P04B05-E1-T1", "K-P04B05-E03-T1"]
STAGEA = os.path.join(RUNS, "analysis")


def camp(*args, **kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CAMPAIGN_TEST")}
    e.update(dict(PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore", CAMPAIGN_TEST_DU="echo 1048576"), **kw)
    p = subprocess.run([sc.VENV_PY, sc.CAMPAIGN, *args], capture_output=True, text=True, env=e)
    return p.returncode, "\n".join(x for x in (p.stdout + p.stderr).splitlines() if "cupy" not in x.lower())


def pj(run):
    return json.load(open(os.path.join(run, "point.json")))


def snapshot(run):
    """{file: content or link target} of a copy (the symbolic links are not followed)."""
    out = {}
    for d, _, fs in os.walk(run):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, run)] = os.readlink(p) if os.path.islink(p) else open(p, "rb").read()
    return out


def copy_run(src, root):
    dst = os.path.join(root, os.path.basename(src))
    os.makedirs(dst)
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if os.path.isdir(p):
            os.makedirs(os.path.join(dst, f))
            for g in os.listdir(p):
                if g.endswith(".nc"):
                    os.symlink(os.path.join(p, g), os.path.join(dst, f, g))
                else:
                    shutil.copy2(os.path.join(p, g), os.path.join(dst, f, g))
        elif not f.endswith(".nc"):
            shutil.copy2(p, dst)
    return dst


def part_a(R, C, st):
    runs = sorted(glob.glob(os.path.join(PILOT, "*", "point.json"))) + sorted(glob.glob(os.path.join(PROD, "*", "point.json")))
    runs = [os.path.dirname(p) for p in runs]
    fired, mins, nchk = {}, {}, 0
    for run in runs:
        cfg = pj(run)
        rid, sr, ct = cfg["run_id"], C.subcrit_series(run, cfg), C.check_times(run)
        nchk += len(ct)
        i, info = C.first_decayed(sr, ct, C.DECAY_RULES)
        if i is not None:
            fired[rid] = (round(ct[i], -2), info["rule"])
            w0, w1 = C.decay_verdict_checked(sr, ct[:i], C.DECAY_RULES)[0], C.decay_verdict_checked(sr, ct[:i + 1], C.DECAY_RULES)[0]
            R.check(f"A {rid}: the chain's checks give none at {ct[i - 1]:.0f} and decayed at {ct[i]:.0f}", w0 is None and
                    w1 == "decayed", f"{w0}, {w1}; {C.late_text(info)}")
        else:
            ends = [C._snap(sr["t"], x) for x in ct]
            q = [c for c in (C._late_cond(sr, ends[:k + 1], C.DECAY_RULES) for k in range(len(ends))) if c]
            mins[rid] = (min(c["q_ratio"] for c in q), min(c["e_ratio"] for c in q))
        z = os.path.join(STAGEA, os.path.basename(os.path.dirname(run)), rid, "cache", "stageA.npz")
        if rid in DEAD and os.path.exists(z):
            with np.load(z) as d:
                k = min(len(d["E_xline"]), len(sr["E_xline"]))
                x = float(np.max(np.abs(d["E_xline"][:k] - sr["E_xline"][:k]) / np.max(d["E_xline"])))
            R.check(f"A {rid}: E_xline = Stage A's", x < 1e-12 and k == len(sr["t"]), f"{x:.1e}")
    n = [sum(r.startswith(d + os.sep) for r in runs) for d in (PILOT, PROD)]
    R.check("A all runs read", n == [14, 52], f"{n}, {nchk} checks")
    R.check("A decayed: only the two pilot runs, at 6100 and 4400, by the late rule", fired == {k: (v, "late") for k, v in
                                                                                              DEAD.items()}, str(fired))
    for lab, sel in (("12 live pilot", [r for r in mins if r[0] in "LK"]), ("52 prod4", [r for r in mins if r[0] == "P"])):
        qm, em = min((mins[r][0], r) for r in sel), min((mins[r][1], r) for r in sel)
        R.info(f"A {lab} ({len(sel)}): smallest Q/peak {qm[0]:.3f} ({qm[1]}), E_nz/peak {em[0]:.2f} ({em[1]})")


def part_b(R, C):
    t = np.arange(0.0, 2001.0, 1.0)
    ck = list(range(100, 2001, 100))

    def sr(e, q, dbx, x=0.0):
        e = np.asarray(e, float)
        return dict(t=t, E_turb=e + x, E_xline=np.full(t.size, x), E_nz=e, dbx=np.full(t.size, dbx) if np.isscalar(dbx) else dbx,
                    e_turb0=float(e[0] + x), t0d=t, q=np.asarray(q, float))

    def first(s, rules):
        for i in range(len(ck)):
            w, inf = C.decay_verdict_checked(s, ck[:i + 1], rules)
            if w:
                return ck[i], w, inf.get("rule")
        return None
    D = C.DECAY_RULES
    dead = 10 * np.exp(-0.03 * t)
    low = np.where(t < 800, 1.0, np.maximum(np.exp(-0.05 * (t - 800)), 2e-3))      # never below 1e-3 E_nz(50): no ratio rule
    rev = np.where((t > 800) & (t < 1150), 2e-3, 1.0)
    late_b = np.where(t < 800, 2.0, 1.2)
    cases = [
        ("dead before 500, undamped x-mode 1.0: new rules", sr(dead, 0.1 * dead, 0.2, 1.0), D, (300, "decayed", "ratio")),
        ("the same series, old rules: never (the x-mode holds E_turb up)", sr(dead, 0.1 * dead, 0.2, 1.0), None, None),
        ("the same without the x-mode, old rules", sr(dead, 0.1 * dead, 0.2), None, (300, "decayed", "ratio")),
        # plateau to 800, then rate 0.05 with the x-mode: mean over (t - 300, t] < 1e-2 of the peak first at 1200
        ("plateau to 800, then collapse, x-mode: late rule", sr(low, low, 0.2, 5.0), D, (1200, "decayed", "late")),
        ("quiet run: Q 1e-7, steady energy", sr(np.full(t.size, 5.0), 1e-7 * (1 + 0.5 * np.sin(t)), 0.1), D, None),
        ("Q collapses, energy steady", sr(np.full(t.size, 5.0), low, 0.2), D, None),
        ("energy collapses to 2e-3 of E_nz(50), Q steady", sr(low, np.ones(t.size), 1.0), D, None),
        # streamer left (dBx 1.2): (a), (b) first hold at 1200, so with the fossil hold of 300 at 1500
        ("collapse with a frozen streamer (dBx 1.2): fossil hold", sr(low, low, late_b, 5.0), D,
         (1500, "decayed", "late")),
        ("revival with a streamer (down over 800..1150)", sr(rev, rev, 2.0), D, None)]
    for name, s, rules, want in cases:
        got = first(s, rules)
        R.check(f"B {name}", got == want, f"{got}, want {want}")
    own = dict(D, t_min=1500.0)
    g = first(cases[3][1], own)
    R.check("B frozen values win: t_min 1500 in point.json -> first check 1500 cannot see an earlier peak", g is None, str(g))
    noise = np.exp(np.random.default_rng(5).normal(0, 0.1, t.size))
    for nm, s1, tc in (("plateau, then collapse", 0.0, 1200), ("plateau, slow decline from 1200, collapse from 1600", 2e-3, 1600)):
        y = 0.16 * np.exp(-s1 * np.clip(t - 1200, 0, tc - 1200) - 0.02 * np.clip(t - tc, 0, None)) * noise
        tr = C.transient(sr(low, y, 1.1), 1900.0)
        R.check(f"B transient: {nm}: 0.16, level 1, to 1200", tr["level"] == 1 and abs(tr["Q_over_QMHD"][0] - 0.16) < 3e-3 and
                abs(tr["window"][1] - 1200) <= 50 and abs(tr["collapse_from"] - tc) <= 50, f"{tr['window']} {tr['collapse_from']} "
                f"{tr['Q_over_QMHD'][0]:.4f}")
    tr = C.transient(cases[0][1], 300.0)
    R.check("B transient: none for a run dead at 300", tr["level"] is None and "before" in tr["reason"], tr["reason"])


def part_c(R, C, root):
    ids = [*DEAD, "K-P04B05-E1-T1"]
    orig = {r: {f: open(os.path.join(PILOT, r, f), "rb").read() for f in ("point.json", "FINAL", "assess.log")} for r in ids}
    d = {r: copy_run(os.path.join(PILOT, r), root) for r in ids}
    s0 = {r: snapshot(d[r]) for r in ids}
    rc, out = camp("recheck-decay", *d.values())
    R.check("C dry run: rc 0, nothing changed", rc == 0 and out.count("DRY RUN") == 3 and {r: snapshot(d[r]) for r in ids} == s0)
    for ln in out.splitlines():
        R.info("C " + ln)
    rc, out = camp("recheck-decay", *d.values(), "--apply")
    want = {"K-P04B03-E03-T1": (6100, 0.161, 1.28, 2175, "saturated"), "K-P04B05-E1-T2": (4400, 0.119, 1.01, 1325, "not settled (cap)")}
    for r, (td, q, b, tp, old) in want.items():
        p, o = pj(d[r]), json.loads(orig[r]["point.json"])
        oc, h, tr = p["outcome"], p["history"], p["outcome"]["transient"]
        R.check(f"C {r}: decayed at {td}, n none, Q ~ 0", rc == 0 and oc["verdict"] == "decayed" and abs(oc["t_decay"] - td) < 1 and
                "n" in oc and oc["n"] is None and "frac_near_n" not in oc and abs(oc["Q_over_QMHD"][0]) < 1e-6,
                f"t_decay {oc.get('t_decay')}, n {oc.get('n')}, Q {oc['Q_over_QMHD'][0]:.1e}")
        R.check(f"C {r}: transient = the report's plateau (level 1, Q {q}, dBx {b}, 500-{tp})", tr["level"] == 1 and
                abs(tr["Q_over_QMHD"][0] - q) < 2e-3 and abs(tr["dbx_max"][0] - b) < 2e-2 and tr["window"] == [500.0, float(tp)],
                f"{tr['Q_over_QMHD'][0]:.4f} {tr['dbx_max'][0]:.3f} {tr['window']}")
        R.check(f"C {r}: old outcome, FINAL text, date and rules version in history; the rest of point.json unchanged",
                len(h) == len(o["history"]) + 1 and h[-1]["action"] == "recheck-decay" and h[-1]["outcome"] == o["outcome"] and
                o["outcome"]["verdict"] == old and h[-1]["final"] == orig[r]["FINAL"].decode().strip() and
                h[-1]["rules_to"] == C.SUBCRIT_RULES and h[-1]["date"] and h[:-1] == o["history"] and
                {k: v for k, v in p.items() if k not in ("outcome", "history")} ==
                {k: v for k, v in o.items() if k not in ("outcome", "history")})
        R.check(f"C {r}: FINAL says decayed, old FINAL kept", "decayed at t" in open(os.path.join(d[r], "FINAL")).read() and
                len(glob.glob(os.path.join(d[r], "FINAL.recheck-*"))) == 1)
    r = "K-P04B05-E1-T1"
    R.check(f"C {r} (settled): no change", snapshot(d[r]) == s0[r])
    s1 = {r: snapshot(d[r]) for r in ids}
    rc, out = camp("recheck-decay", *d.values(), "--apply")
    R.check("C second --apply: nothing to do", rc == 0 and out.count("nothing to do") == 2 and {r: snapshot(d[r]) for r in ids} == s1)
    rc, out = camp("reopen", d["K-P04B05-E1-T2"], "--t-end", "12000", "--cap", "12000", "--dry-run")
    R.check("C a relabelled run is not reopened without --force", rc != 0 and "outcome 'decayed'" in out, out[-160:])
    rc, out = camp("reopen", d[r], "--t-end", "12000", "--cap", "12000", "--dry-run")
    R.check("C a settled run of stationarity-2 is reopened under stationarity-3", rc == 0 and "stationarity-3" in out, out[:160])
    rc1, o1 = camp("recheck-decay", os.path.join(PROD, "P09B02-T1-k8"))
    os.remove(os.path.join(copy_run(os.path.join(PILOT, "K-P04B05-E03-T1"), os.path.join(root, "..", "C2")), "FINAL"))
    rc2, o2 = camp("recheck-decay", os.path.join(root, "..", "C2", "K-P04B05-E03-T1"), "--apply")
    R.check("C refused: prod4 run, run without FINAL", rc1 != 0 and "subcritical" in o1 and rc2 != 0 and "not FINAL" in o2)
    R.check("C the pilot's own files are untouched", orig == {r: {f: open(os.path.join(PILOT, r, f), "rb").read() for f in (
        "point.json", "FINAL", "assess.log")} for r in ids})


def part_d(R, C, st):
    live = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(PILOT, "*", "point.json")))
    changed = []
    for rid in live:
        cfg = pj(os.path.join(PILOT, rid))
        sr, sub = C.subcrit_series(os.path.join(PILOT, rid), cfg), cfg["subcrit"]
        a = st.assess_subcrit(sr, sub["t_stat_min"], sub["params"], sub["rules"])
        b = st.assess_subcrit(sr, sub["t_stat_min"], dict(st.RULES, cap=sub["cap"]), st.RULES_VERSION)
        if rid not in DEAD and a["settled"] != (rid in SETTLED):
            changed.append(rid + " (frozen rules: not as at FINAL)")
        if a["failing"] != b["failing"]:
            changed.append(rid)
        g = b["tests"]
        R.info(f"D {rid}: rel. change Q {g['drift_Q']['rel_mean']:+.2f} ({g['drift_Q']['guard']}), dBx "
               f"{g['drift_dbx']['rel_mean']:+.3f} ({g['drift_dbx']['guard']}); {st.why(a)} -> {st.why(b)}")
        if rid == "K-P04B03-E03-T1":
            R.check("D K-P04B03-E03-T1: settled under its frozen rules, fails the Q drift test now, with the MSER warning",
                    a["settled"] and "drift_Q" in b["failing"] and len(b["warnings"]) == 1)
    R.check("D no other run changes its verdict or failing tests", changed == ["K-P04B03-E03-T1"], str(changed))


def part_e(R, C, root):
    src = os.path.join(RUNS, "subcrit_test", "t4_line", "R", "T4-B05-T1")
    don = os.path.join(root, "DON")
    shutil.copytree(src, don)
    p = pj(don)
    p["run_id"] = "DON"
    C.write_point(don, p)
    last = C.final_state(don)[0]
    ts = dict(CAMPAIGN_TEST_STAT="20,10,40,5,1")
    kb = [0.282842712474619, 0.4, 0.565685424949238]
    cmd = ["line-make", root, "U", "--kP", repr(p["kP"]), "--donor", don, "--kb-list", ",".join(map(repr, kb)), "--tier", "T1",
           "--grid", "48,24,48", "--seg", "10", "--cadence", "test", "--cap", "30", "--bisect-depth", "0"]
    before = sorted(os.listdir(root))
    rc, out = camp(*cmd, "--dry-run", **ts)
    R.check("E line-make --dry-run: nothing written", rc == 0 and "U-B06-T1" in out and sorted(os.listdir(root)) == before, out[-200:])
    rc, out = camp(*cmd, **ts)
    run = os.path.join(root, "U-B06-T1")

    def same(a, b):
        return open(a, "rb").read() == open(b, "rb").read()
    R.check("E first member at kb 0.2828 > donor's, from the donor's last state; cap 30 in point.json", rc == 0 and
            same(os.path.join(run, "donor_state.nc"), last) and pj(run)["subcrit"]["cap"] == 30.0 and p["kb"] < kb[0], out[-200:])

    def finish(run, verdict):      # what the chain would leave: states of earlier segments removed, the last one kept
        segs = C.seg_names(run)
        for i, s in enumerate(segs):
            open(os.path.join(run, s, "SEG_OK"), "w").write(f"{10.0 * (i + 1)} x\n")
        open(os.path.join(run, segs[-1], "state.nc"), "wb").write(open(last, "rb").read() + os.path.basename(run).encode())
        q = pj(run)
        q["outcome"] = dict(verdict=verdict, trend500=dict(slope=0.0, sigma=1.0, dbx_mean=2.0))
        C.write_point(run, q)
        open(os.path.join(run, "FINAL"), "w").write("test\n")
        return os.path.join(run, segs[-1], "state.nc")
    s1 = finish(run, "saturated")
    rc, out = camp("line-advance", root, "U", **ts)
    r2 = os.path.join(root, "U-B07-T1")
    R.check("E next member (kb 0.4) starts from the first one's final state", rc == 0 and os.path.exists(r2) and
            same(os.path.join(r2, "donor_state.nc"), s1) and pj(r2)["subcrit"]["cap"] == 30.0, out[-200:])
    finish(r2, "decayed")
    rc, out = camp("line-advance", root, "U", **ts)
    L = json.load(open(os.path.join(root, "lines", "U.json")))
    R.check("E decayed at 0.4: line done, edge (0.282843, 0.4) in ascending order, no bisection member", L["status"] == "done" and
            L["bisect"]["edge"].startswith("kappa_beta in (0.282843, 0.4) [U-B07-T1 decayed") and not
            glob.glob(os.path.join(root, "U-B06.*")), L["bisect"]["edge"])
    rc, out = camp("line-make", os.path.join(root, "x"), "U04", "--kP", "0.8", "--donor", os.path.join(PILOT, "L04-B05-T1"), "--kb-list",
                   "0.282842712474619", "--tier", "T1", "--cap", "10000", "--bisect-depth", "0", "--dry-run")
    R.check("E the real case: L04-B05-T1 gives its state at t = 1e4 (not 1500, as it gave L04-B04)", rc == 0 and
            "L04-B05-T1/t10000/state.nc" in out and "donor FINAL" in out and not os.path.exists(os.path.join(root, "x")), out[-330:])


def part_f(R, work):
    old = os.path.join(work, "f_old")
    os.makedirs(old)
    txt = subprocess.run(["git", "-C", REPO, "show", "pilot-1e4:zpinch_tools/stage4a/f_analyse.py"], capture_output=True, check=True)
    open(os.path.join(old, "f_analyse.py"), "wb").write(txt.stdout)
    new = os.path.join(REPO, "zpinch_tools", "stage4a", "f_analyse.py")

    def fa(script, src):
        """(rc, RUN/analysis.txt, stderr) on a copy of src: f_analyse.py writes into the run folder."""
        run = os.path.join(work, "F", os.path.basename(src))
        if not os.path.exists(run):
            copy_run(src, os.path.join(work, "F"))
        out = os.path.join(run, "analysis.txt")
        if os.path.exists(out):
            os.remove(out)
        p = subprocess.run([sc.VENV_PY, "-W", "ignore", script, run], capture_output=True, text=True, env=dict(
            os.environ, PYTHONPATH=os.path.join(RUNS, "tools"), PYTHONDONTWRITEBYTECODE="1"))
        return p.returncode, open(out).read() if p.returncode == 0 else "", p.stderr
    before = {r: sorted(os.listdir(os.path.join(PROD, r))) for r in ("P04B09-T2-k8", "P09B02-T1-k8")}
    rc, o, e = fa(new, os.path.join(PILOT, "K-P04B05-E1-T1"))
    rc0, o0, _ = fa(os.path.join(old, "f_analyse.py"), os.path.join(PILOT, "K-P04B05-E1-T1"))
    h, h0 = ([x for x in z.splitlines() if x.startswith("segments")] for z in (o, o0))
    R.check("F copy of a pilot run: all 100 segments, to t = 10000 (before: 99, to 9900)", rc == 0 and h and "100/100" in h[0] and
            "-10000.1" in h[0] and rc0 == 0 and "99/99" in h0[0], f"{h} / {h0} {e[-200:] if rc else ''}")
    for rid in before:
        a, b = fa(new, os.path.join(PROD, rid)), fa(os.path.join(old, "f_analyse.py"), os.path.join(PROD, rid))
        R.check(f"F prod4 {rid}: output byte-identical", a[0] == b[0] == 0 and a[1] == b[1] and len(a[1]) > 200, f"{len(a[1])} characters"
                + (a[2][-200:] if a[0] else ""))
    R.check("F nothing written into the prod4 runs", before == {r: sorted(os.listdir(os.path.join(PROD, r))) for r in before})


def part_g(R, root, work):
    out = os.path.join(work, "stageA")
    p = subprocess.run([sc.VENV_PY, "-W", "ignore", os.path.join(REPO, "zpinch_tools", "analysis", "zp_report.py"), root, "--out", out,
                        "--jobs", "3"], capture_output=True, text=True, env=dict(os.environ, ZP_CAMPAIGN_DIR=os.path.dirname(sc.CAMPAIGN)))
    R.check("G Stage A of the relabelled copies: rc 0", p.returncode == 0, (p.stdout + p.stderr)[-300:] if p.returncode else "")
    c = os.path.join(out, os.path.basename(root), "_campaign")
    rows = {r["run_id"]: r for r in csv.DictReader(open(os.path.join(c, "summary.csv")))}
    for r, td in DEAD.items():
        x = rows[r]
        R.check(f"G {r}: verdict decayed, n and frac_near_n empty, t_decay {td}, transient level 1, A8 n/a", x["verdict"] == "decayed"
                and x["n"] == x["frac_near_n"] == "" and abs(float(x["t_decay"]) - td) < 1 and x["transient_level"] == "1" and
                x["a8_verdict"].startswith("n/a: decayed") and x["a8_settled"] == "", f"Q_tr {x['transient_Q']} a8 {x['a8_verdict']}")
    x = rows["K-P04B05-E1-T1"]
    R.check("G the settled run: n 2, transient columns empty", x["n"] == "2" and x["t_decay"] == x["transient_level"] == "" and
            x["a8_settled"] == "True")
    new, old = (json.load(open(os.path.join(d, "K-P04B05-E1-T1", "numbers.json")))["numbers"] for d in
                (os.path.join(out, os.path.basename(root)), os.path.join(STAGEA, "subcrit_pilot")))
    R.check("G the settled run: every number except A8 equals the existing Stage A output", {k: v for k, v in new.items() if k != "A8"} ==
            {k: v for k, v in old.items() if k != "A8"} and new["A8"]["failing"] == old["A8"]["failing"], f"{len(new)} entries")
    f = sorted(os.path.basename(q) for q in glob.glob(os.path.join(c, "figs", "C*.png")))
    R.check("G figures C1-C4 written", len(f) == 4, str(f))
    R.info(f"G look at {c}/figs")


def main():
    work, parts = os.path.abspath(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "ABCDEFG"
    if os.path.exists(work):
        raise SystemExit(f"{work} exists")
    os.makedirs(work)
    R = sc.Report("test 8 (stationarity-3 decay rules, recheck-decay, lines, Stage A)")
    C = sc.campaign()
    st = C._stationarity()
    R.info(f"rules {C.SUBCRIT_RULES}; stationarity.py {st.__file__}")
    if "A" in parts:
        part_a(R, C, st)
    if "B" in parts:
        part_b(R, C)
    croot = os.path.join(work, "copies")
    if "C" in parts:
        os.makedirs(croot)
        os.makedirs(os.path.join(work, "C2"))
        part_c(R, C, croot)
    if "D" in parts:
        part_d(R, C, st)
    if "E" in parts:
        os.makedirs(os.path.join(work, "line"))
        part_e(R, C, os.path.join(work, "line"))
    if "F" in parts:
        os.makedirs(os.path.join(work, "F"))
        part_f(R, work)
    if "G" in parts and "C" in parts:
        part_g(R, croot, work)
    return R.done()


if __name__ == "__main__":
    sys.exit(main())
