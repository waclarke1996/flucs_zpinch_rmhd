#!/usr/bin/env python3
"""
Subcritical tooling, test 6 (CPU): rules "stationarity-1" (2026-12-14), `campaign.py reopen`, line-advance safety.
Copy: flucs/zpinch_tools/subcrit/subcrit_t6_stationarity.py.
Usage: CAMPAIGN_PY=<branch campaign.py> python subcrit_t6_stationarity.py WORK      (WORK must not exist)

A  rules through `campaign.py assess` on synthetic 0..10000 runs (zp_analysis tests/test_stationarity.build_run;
   segments of 1000, real rules): plateau / ramp / two levels with many switches -> FINAL saturated (window from
   assess_subcrit); slow drift / two levels with few switches -> EXTEND to 12000; with --apply: outcome written
   (stationarity entry), EXTEND adds t11000, t12000 (exit 10); at the cap (cap = 10000) -> FINAL "not settled (cap)".
B  reopen on a copy of runs/subcrit_test/t4_line/R (tiny-grid FINAL line members, segments of 10): dry run changes
   nothing; reopen keeps the outcome / FINAL text in point.json history, removes outcome and FINAL, adds segments
   from the final validated state, refreshes run.sh, archives the queue done entry and enqueues; a second reopen is a
   no-op; refused: decayed EARLY_STOP (accepted with --force), not subcritical, claimed by a worker.
   B2: verdict under the new rules with shortened constants (CAMPAIGN_TEST_STAT t_init 20, ext 10, cap 40,
   min_window 5, block 1): reopen to the current end, assess --apply -> EXTEND (t0030 from t0020/state.nc) or FINAL
   with outcome.stationarity.
C  line-advance: a reopened current member never advances its line (line file unchanged); a next point that already
   exists pauses the line and creates nothing; advancing is idempotent (second and third calls change nothing).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/flucs_work/flucs/zpinch_tools/subcrit"))
import subcrit_common as sc  # noqa: E402

AN = os.path.expanduser("~/flucs_work/flucs/zpinch_tools/analysis")
T4 = os.path.expanduser("~/flucs_work/runs/subcrit_test/t4_line/R")
CAMP = sc.CAMPAIGN
TEST_STAT = "20,10,40,5,1"


def env(**kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CAMPAIGN_TEST")}
    e.update(PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore", **kw)
    return e


def camp(*args, **kw):
    p = subprocess.run([sc.VENV_PY, CAMP, *args], capture_output=True, text=True, env=env(**kw))
    out = "\n".join(x for x in (p.stdout + p.stderr).splitlines() if "cupy" not in x.lower() and "warn" not in x.lower())
    return p.returncode, out


def tree_hash(root):
    h = hashlib.md5()
    for d, ds, fs in sorted(os.walk(root)):
        ds.sort()
        for f in sorted(fs):
            p = os.path.join(d, f)
            h.update(os.path.relpath(p, root).encode())
            h.update(open(p, "rb").read() if os.path.getsize(p) < 5e6 else str(os.path.getsize(p)).encode())
    return h.hexdigest()


def pj(run):
    return json.load(open(os.path.join(run, "point.json")))


def part_a(R, work):
    sys.path.insert(0, AN)
    sys.path.insert(0, os.path.join(AN, "tests"))
    import test_stationarity as ts6
    cm = sc.campaign()
    root = os.path.join(work, "A")
    runs = {}
    for rid, kind, seed in (("P", "plateau", 21), ("R", "ramp", 22), ("D", "drift", 23), ("F", "two_few", 24),
                            ("M", "two_many", 25)):
        run, _ = ts6.build_run(root, rid, kind, seed)
        p = pj(run)
        p.update(seg=1000.0, cadence="test", amplitude=1e-5, seed=257, gamma_damped=0.0, auto_extend=True,
                 decay_check=True, ic=dict(type="continuation", kick=None, donor=None, scale_fields=[1.0] * 4),
                 subcrit=cm.subcrit_rules(300.0))
        p.pop("outcome", None)
        cm.write_point(run, p)
        runs[rid] = run
    R.info(f"A: synthetic runs in {root}; subcrit = {json.dumps(pj(runs['P'])['subcrit'])[:160]}...")
    exp = dict(P="FINAL (outcome saturated)", R="FINAL (outcome saturated)", M="FINAL (outcome saturated)",
               D="EXTEND to 12000", F="EXTEND to 12000")
    for rid, run in runs.items():
        rc, out = camp("assess", run)
        line = [x for x in out.splitlines() if x.startswith(rid + ":")]
        R.check(f"A assess {rid}: {exp[rid]}", rc == 0 and line and exp[rid] in line[0], (line or [out[-300:]])[0][:260])
    # window of R starts after the ramp
    rc, out = camp("assess", runs["R"])
    m = re.search(r"window \[(\d+), (\d+)\]", out)
    R.check("A ramp: window starts after the ramp (>= 2500)", m and float(m.group(1)) >= 2500, m.group(0) if m else out)
    # --apply on copies
    for rid in ("P", "D"):
        c = runs[rid] + "_apply"
        shutil.copytree(runs[rid], c)
        rc, out = camp("assess", c, "--apply")
        if rid == "P":
            oc = pj(c).get("outcome") or {}
            stt = oc.get("stationarity") or {}
            R.check("A apply P: FINAL, outcome saturated with the stationarity entry",
                    rc == 0 and os.path.exists(os.path.join(c, "FINAL")) and oc.get("verdict") == "saturated" and
                    stt.get("rules_version") == cm.SUBCRIT_RULES and oc.get("window", [None])[0] == stt.get("window", [0])[0],
                    f"rc {rc}, verdict {oc.get('verdict')}, window {oc.get('window')}, A8 {stt.get('window')}, "
                    f"why {stt.get('why')}")
        else:
            segs = cm.seg_names(c)
            ok = rc == 10 and segs[-2:] == ["t11000", "t12000"] and not os.path.exists(os.path.join(c, "FINAL"))
            toml = open(os.path.join(c, "t11000", "input.toml")).read()
            R.check("A apply D: EXTEND adds t11000, t12000 (exit 10), restart from t10000",
                    ok and 'restart_from = "../t10000/state.nc"' in toml and
                    'restart_from = "../t11000/state.nc"' in open(os.path.join(c, "t12000", "input.toml")).read(),
                    f"rc {rc}, last segments {segs[-3:]}")
            R.check("A apply D: run.sh = the branch chain_run.sh",
                    open(os.path.join(c, "run.sh")).read() == open(os.path.join(os.path.dirname(CAMP), "chain_run.sh")).read())
    # cap
    c = runs["D"] + "_cap"
    shutil.copytree(runs["D"], c)
    p = pj(c)
    p["subcrit"]["cap"] = 10000.0
    cm.write_point(c, p)
    rc, out = camp("assess", c, "--apply")
    oc = pj(c).get("outcome") or {}
    R.check("A cap: FINAL 'not settled (cap)' with the failing tests", rc == 0 and oc.get("verdict") == "not settled (cap)"
            and "drift_dbx" in (oc.get("open_reasons") or []), f"rc {rc}, {oc.get('verdict')}, {oc.get('open_reasons')}")


def part_b(R, work):
    root = os.path.join(work, "B", "R")
    shutil.copytree(T4, root)
    run = os.path.join(root, "T4-B04-T1")
    before = pj(run)
    h0 = tree_hash(root)
    rc, out = camp("reopen", run, "--t-end", "40", "--dry-run")
    R.check("B dry run: rc 0, nothing changed", rc == 0 and tree_hash(root) == h0, out.splitlines()[0][:200] if out else "")
    rc, out = camp("reopen", run, "--t-end", "40")
    R.info("B reopen: " + out.replace("\n", " | ")[:400])
    p = pj(run)
    h = (p.get("history") or [{}])[-1]
    R.check("B reopen rc 0; history entry with the old outcome, FINAL text, rules versions",
            rc == 0 and h.get("action") == "reopen" and h.get("outcome") == before.get("outcome") and
            h.get("final") and h.get("rules_to") == sc.campaign().SUBCRIT_RULES and h.get("t_end_target") == 40.0,
            f"{ {k: h.get(k) for k in ('action', 'rules_from', 'rules_to', 't_end_before', 't_state', 'rank')} }")
    R.check("B outcome removed, subcrit = current rules (t_stat_min kept)", "outcome" not in p and
            p["subcrit"].get("rules") == sc.campaign().SUBCRIT_RULES and
            p["subcrit"]["t_stat_min"] == before["subcrit"]["t_stat_min"], json.dumps(p["subcrit"])[:150])
    R.check("B FINAL removed (kept as FINAL.reopened-*)", not os.path.exists(os.path.join(run, "FINAL")) and
            any(f.startswith("FINAL.reopened-") for f in os.listdir(run)))
    segs = sc.campaign().seg_names(run)
    t3 = open(os.path.join(run, "t0030", "input.toml")).read() if os.path.exists(os.path.join(run, "t0030")) else ""
    t4 = open(os.path.join(run, "t0040", "input.toml")).read() if os.path.exists(os.path.join(run, "t0040")) else ""
    R.check("B segments t0030, t0040 added from the final validated state t0020/state.nc",
            segs[-2:] == ["t0030", "t0040"] and 'restart_from = "../t0020/state.nc"' in t3 and
            'restart_from = "../t0030/state.nc"' in t4 and os.path.exists(os.path.join(run, "t0020", "state.nc")),
            f"{segs}")
    R.check("B run.sh refreshed (branch chain_run.sh)",
            open(os.path.join(run, "run.sh")).read() == open(os.path.join(os.path.dirname(CAMP), "chain_run.sh")).read())
    q = os.path.join(root, "queue")
    R.check("B queue: done entry archived in queue/history, todo/T1/00_T4-B04-T1 written",
            not os.path.exists(os.path.join(q, "done", "00_T4-B04-T1")) and
            os.path.exists(os.path.join(q, "todo", "T1", "00_T4-B04-T1")) and
            any(f.startswith("00_T4-B04-T1.") and not f.startswith("00_T4-B04-T1.owner") for f in os.listdir(os.path.join(q, "history"))),
            f"history {sorted(os.listdir(os.path.join(q, 'history')))}")
    R.check("B assess.log has the reopen line", "reopen to t_end 40" in open(os.path.join(run, "assess.log")).read())
    h1 = tree_hash(root)
    rc, out = camp("reopen", run, "--t-end", "40")
    R.check("B second reopen: no-op (tree unchanged)", rc == 0 and tree_hash(root) == h1 and "nothing to do" in out, out[:200])
    rc, out = camp("reopen", run, "--t-end", "30")
    R.check("B reopen to a smaller T: no-op", rc == 0 and tree_hash(root) == h1, out[:200])
    # refusals
    dec = os.path.join(root, "T4-B03.5-T1")
    hd = tree_hash(dec)
    rc, out = camp("reopen", dec, "--t-end", "40")
    R.check("B decayed EARLY_STOP: refused, nothing changed", rc != 0 and "EARLY_STOP" in out and tree_hash(dec) == hd, out[-200:])
    rc, out = camp("reopen", dec, "--t-end", "40", "--force")
    p = pj(dec)
    R.check("B decayed with --force: reopened, EARLY_STOP kept as EARLY_STOP.reopened-*, history has its text",
            rc == 0 and not os.path.exists(os.path.join(dec, "EARLY_STOP")) and
            p["history"][-1].get("early_stop") and p["history"][-1].get("forced"), out[-200:])
    rc, out = camp("reopen", os.path.join(root, "D0"), "--t-end", "40")
    R.check("B not subcritical (donor D0): refused", rc != 0 and "subcritical runs only" in out, out[-160:])
    open(os.path.join(q, "claimed", "00_T4-B05-T1"), "w").write("T4-B05-T1\n")
    h5 = tree_hash(os.path.join(root, "T4-B05-T1"))
    rc, out = camp("reopen", os.path.join(root, "T4-B05-T1"), "--t-end", "40")
    R.check("B claimed by a worker: refused, nothing changed", rc != 0 and "claimed" in out and
            tree_hash(os.path.join(root, "T4-B05-T1")) == h5, out[-160:])
    os.remove(os.path.join(q, "claimed", "00_T4-B05-T1"))
    rc, out = camp("reopen", os.path.join(root, "T4-B03.75-T1"), "--t-end", "40", "--queue-rank", "7")
    R.check("B --queue-rank 7: todo/T1/07_T4-B03.75-T1", rc == 0 and os.path.exists(os.path.join(q, "todo", "T1",
            "07_T4-B03.75-T1")) and pj(os.path.join(root, "T4-B03.75-T1"))["history"][-1]["rank"] == 7, out[-160:])
    # B2: verdict under the new rules (shortened constants), on a fresh copy
    root2 = os.path.join(work, "B2", "R")
    shutil.copytree(T4, root2)
    run2 = os.path.join(root2, "T4-B05-T1")
    rc, out = camp("reopen", run2, "--t-end", "20", CAMPAIGN_TEST_STAT=TEST_STAT)
    R.check("B2 reopen to the current end (no segment added)", rc == 0 and "no segment added" in out and
            sc.campaign().seg_names(run2)[-1] == "t0020", out.splitlines()[0][:200] if out else "")
    R.info("B2 current data under the new rules: " + " | ".join(x.strip() for x in out.splitlines() if "current data" in x))
    rc, out = camp("assess", run2, "--apply", CAMPAIGN_TEST_STAT=TEST_STAT)
    last = open(os.path.join(run2, "assess.log")).read().strip().splitlines()[-1]
    if rc == 10:
        t3 = open(os.path.join(run2, "t0030", "input.toml")).read()
        R.check("B2 verdict under the new rules: EXTEND to 30 from t0020/state.nc (exit 10)",
                "window [" in last and "EXTEND to 30" in last and 'restart_from = "../t0020/state.nc"' in t3, last[-220:])
    else:
        oc = pj(run2).get("outcome") or {}
        R.check("B2 verdict under the new rules: FINAL with outcome.stationarity", rc == 0 and "window [" in last and
                (oc.get("stationarity") or {}).get("rules_version") == sc.campaign().SUBCRIT_RULES, last[-220:])
    p = pj(run2)
    p["subcrit"]["cap"] = 20.0
    for s in sc.campaign().seg_names(run2):
        if s != "t0010" and s != "t0020":
            shutil.rmtree(os.path.join(run2, s))
    sc.campaign().write_point(run2, p)
    rc, out = camp("assess", run2, "--apply", CAMPAIGN_TEST_STAT=TEST_STAT)
    oc = pj(run2).get("outcome") or {}
    R.check("B2 at the cap (cap 20): FINAL, outcome saturated or not settled (cap)", rc == 0 and
            oc.get("verdict") in ("saturated", "not settled (cap)") and os.path.exists(os.path.join(run2, "FINAL")),
            f"rc {rc}: {oc.get('verdict')} {(oc.get('stationarity') or {}).get('why')}")


def _line(root):
    return json.load(open(os.path.join(root, "lines", "T4.json")))


def _set_line(root, L):
    json.dump(L, open(os.path.join(root, "lines", "T4.json"), "w"), indent=1)


def part_c(R, work):
    cm = sc.campaign()
    # C1: reopened current member
    root = os.path.join(work, "C1", "R")
    shutil.copytree(T4, root)
    camp("reopen", os.path.join(root, "T4-B04-T1"), "--t-end", "30")
    L = _line(root)
    L.update(status="active", phase="scan", current="T4-B04-T1")
    for h in L["history"]:
        if h["run_id"] == "T4-B04-T1":
            h["verdict"] = None
    _set_line(root, L)
    open(os.path.join(root, "T4-B04-T1", "FINAL"), "w").write("test: FINAL again after the reopen\n")
    h0 = tree_hash(root)
    rc, out = camp("line-advance", root, "T4")
    R.check("C1 reopened current member: line not advanced, nothing changed", rc == 0 and "reopened" in out and
            tree_hash(root) == h0, out[-200:])
    # C2: next point exists
    root = os.path.join(work, "C2", "R")
    shutil.copytree(T4, root)
    L = _line(root)
    L.update(status="active", phase="scan", current="T4-B05-T1")
    for h in L["history"]:
        if h["run_id"] == "T4-B05-T1":
            h["verdict"] = None
    for p in L["points"]:
        if p["run_id"] == "T4-B04-T1":
            p["status"] = "pending"          # the next point of the scan, whose folder exists
    _set_line(root, L)
    dirs0 = sorted(os.listdir(root))
    hb4 = tree_hash(os.path.join(root, "T4-B04-T1"))
    rc, out = camp("line-advance", root, "T4")
    L2 = _line(root)
    R.check("C2 next point exists: line paused, no folder created, the existing point untouched",
            rc == 0 and L2["status"].startswith("paused: next point T4-B04-T1 already exists") and
            sorted(os.listdir(root)) == dirs0 and tree_hash(os.path.join(root, "T4-B04-T1")) == hb4, L2["status"])
    # C3: idempotent advance to a new point
    root = os.path.join(work, "C3", "R")
    shutil.copytree(T4, root)
    L = _line(root)
    L.update(status="active", phase="scan", current="T4-B05-T1")
    for h in L["history"]:
        if h["run_id"] == "T4-B05-T1":
            h["verdict"] = None
    L["points"].insert(1, dict(kb=0.17, label=cm.kb_label(0.17), run_id=None, status="pending"))
    _set_line(root, L)
    dirs0 = set(os.listdir(root))
    rc1, out1 = camp("line-advance", root, "T4", CAMPAIGN_TEST_STAT=TEST_STAT)
    new = sorted(set(os.listdir(root)) - dirs0)
    h1 = tree_hash(root)
    rc2, out2 = camp("line-advance", root, "T4", CAMPAIGN_TEST_STAT=TEST_STAT)
    rc3, out3 = camp("line-advance", root, "T4", CAMPAIGN_TEST_STAT=TEST_STAT)
    R.check("C3 first line-advance makes exactly one new member and its todo entry",
            rc1 == 0 and len(new) == 1 and os.path.exists(os.path.join(root, "queue", "todo", "T1", "00_" + new[0])),
            f"{new}; {out1.splitlines()[-1][:160] if out1 else ''}")
    R.check("C3 second and third calls: nothing changed (idempotent)", rc2 == 0 and rc3 == 0 and tree_hash(root) == h1,
            f"{out2.splitlines()[-1][:120] if out2 else ''}")


def main(work):
    if os.path.exists(work):
        raise SystemExit(f"{work} exists")
    os.makedirs(work)
    R = sc.Report("test 6 (stationarity rules, reopen, line safety)")
    for f in (part_a, part_b, part_c):
        try:
            f(R, work)
        except Exception as e:                      # noqa: BLE001
            import traceback
            R.check(f"{f.__name__} ran without exception", False, traceback.format_exc(limit=4)[-600:])
    return R.done(os.path.join(work, "result.txt"))


if __name__ == "__main__":
    sys.exit(main(os.path.abspath(sys.argv[1])))
