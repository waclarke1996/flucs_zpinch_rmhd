#!/usr/bin/env python3
"""
Subcritical tooling, test 4 (GPU): a continuation line advanced automatically by a real lane worker (48x24x48).
  setup WORKDIR: donor chain D0 (kP 2.26, kb 0.283, kick E = 1, 3 x 10 R/vA) run first by run.sh; then
    line-make R T4 --kb-list 0.2, 0.1414, 0.1 (B05, B04, B03; all interchange-unstable at kP 2.26) and one worker
    folder (rtx, CAMP = branch campaign.py). Test environment (run.sh): CAMPAIGN_TEST_DECAY (subcrit t_init 20,
    t_stat 10, t_stat_max 20, ext 10, t_stat_min 5, T_REF 5; natural decay rules off), CAMPAIGN_TEST_RULE (T0_OFFSET 2),
    CAMPAIGN_TEST_FORCE_DECAY = T4-B03-T1, T4-B03.5-T1 (forced "decayed"), CAMPAIGN_TEST_LINE_CAP_OK = 1.
  Expected: B05 -> B04 -> B03 (decayed: edge) -> bisection 1 at m = 3.5 from B04 (decayed) -> bisection 2 at
    m = 3.75 from B04 (the last saturated state) -> line done; 5 runs done, none failed.
  check WORKDIR: LINE.json, queue, provenance (donor copies byte-identical to the donors' final states), first
    segment inputs, first record at t = 0, outcomes.
Copy: flucs/zpinch_tools/subcrit/.
"""
import filecmp
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subcrit_common as sc  # noqa: E402

TINY = ["--tier", "T1", "--grid", "48,24,48", "--nu-perp", "2e-6", "--nu-z", "1e-8", "--cadence", "test", "--seg", "10"]
KP = "2.2627417"


def setup_donor(work):
    R = os.path.join(work, "R")
    os.makedirs(R, exist_ok=True)
    subprocess.run([sc.VENV_PY, sc.CAMPAIGN, "make", os.path.join(R, "D0"), "--kP", KP, "--kb", "0.28284271", *TINY,
                    "--t-end", "30", "--ic", "kick", "--kick-energy", "1.0"], check=True)


def setup_line(work):
    R = os.path.join(work, "R")
    subprocess.run([sc.VENV_PY, sc.CAMPAIGN, "line-make", R, "T4", "--kP", KP, "--donor", os.path.join(R, "D0"),
                    "--kb-list", "0.2,0.1414213562373095,0.1", *TINY], check=True)
    subprocess.run([sc.VENV_PY, sc.CAMPAIGN, "workers", R, "--workers", "rtx:1", "--camp", sc.CAMPAIGN], check=True)


def check(work):
    R = sc.Report("test 4 (line through a lane worker)")
    root = os.path.join(work, "R")
    L = json.load(open(os.path.join(root, "lines", "T4.json")))
    want_ids = ["T4-B05-T1", "T4-B04-T1", "T4-B03-T1", "T4-B03.5-T1", "T4-B03.75-T1"]
    want_roles = ["scan", "scan", "scan", "bisect 1", "bisect 2"]
    want_donor = ["D0", "T4-B05-T1", "T4-B04-T1", "T4-B04-T1", "T4-B04-T1"]
    h = L["history"]
    R.check("line status done", L["status"] == "done", f"{L['status']}; edge {L['bisect'].get('edge')}")
    R.check("run sequence", [x["run_id"] for x in h] == want_ids, str([x["run_id"] for x in h]))
    R.check("roles", [x["role"] for x in h] == want_roles, str([x["role"] for x in h]))
    R.check("donors (bisection from the last saturated state)", [x["donor"] for x in h] == want_donor,
            str([x["donor"] for x in h]))
    v = [x["verdict"] for x in h]
    R.check("verdicts: B03 and B03.5 decayed (forced), the others saturated / cap",
            v[2] == "decayed" and v[3] == "decayed" and all(x in ("saturated", "not saturated (cap)") for x in
                                                             (v[0], v[1], v[4])), str(v))
    R.check("points: B05, B04 advanced, B03 = edge", [p["status"] for p in L["points"]][2] == "decayed",
            str([(p["label"], p["status"]) for p in L["points"]]))
    q = os.path.join(root, "queue")
    done = sorted(e for e in os.listdir(os.path.join(q, "done")) if not e.endswith(".owner"))
    failed = os.listdir(os.path.join(q, "failed"))
    todo = [e for d in glob.glob(os.path.join(q, "todo", "*")) for e in os.listdir(d)]
    R.check("queue: 5 done, 0 failed, 0 todo", len(done) == 5 and not failed and not todo,
            f"done {done}, failed {failed}, todo {todo}")
    for x in h:
        run = os.path.join(root, x["run_id"])
        p = json.load(open(os.path.join(run, "point.json")))
        ic, oc = p.get("ic", {}), p.get("outcome", {})
        d = ic.get("donor") or {}
        ok_ic = ic.get("type") == "continuation" and d.get("run_id") == x["donor"] and p.get("line") == "T4" \
            and p.get("mode") == "subcrit" and set(d.get("parameters", {})) >= {"kP", "kb", "nx", "nz"}
        same = filecmp.cmp(os.path.join(run, "donor_state.nc"), d.get("state_src", "/nonexistent"), shallow=False) \
            if os.path.exists(d.get("state_src", "/nonexistent")) else None
        inp = open(os.path.join(run, "t0010", "input.toml")).read()
        ok_inp = 'restart_from = "../donor_state.nc"' in inp and "reset_time = true" in inp
        t0, _ = sc.diag_first(os.path.join(run, "t0010"), ["E"])
        keys = {"verdict", "window", "trend500", "e_turb0", "e_turb_ref", "t_ref", "t_end"}
        ok_ic = ok_ic and p.get("e_ref", {}).get("value") == 238.4293 and "definition" in p.get("e_ref", {})
        R.check(f"{x['run_id']}: provenance, donor copy, first input, t0 = 0, outcome",
                ok_ic and same is not False and ok_inp and t0 == 0.0 and keys <= set(oc) and
                oc.get("verdict") == x["verdict"],
                f"kb {p['kb']:.6g} donor {d.get('run_id')} t_state {d.get('t_state')} copy identical "
                f"{same} t0 {t0:g}; outcome {oc.get('verdict')} window {oc.get('window')}"
                + (f" t_decay {oc.get('t_decay')}" if "t_decay" in oc else "")
                + (f" Q {oc['Q_over_QMHD'][0]:.3f}+-{oc['Q_over_QMHD'][1]:.3f}" if "Q_over_QMHD" in oc else ""))
    wl = open(glob.glob(os.path.join(root, "workers", "*", "run.log"))[0], encoding="utf-8", errors="replace").read()
    R.info("worker log: " + " | ".join(x[26:150] for x in wl.splitlines() if "line-advance" in x or "done" in x))
    return R.done(os.path.join(work, "result.txt"))


if __name__ == "__main__":
    what, work = sys.argv[1], os.path.abspath(sys.argv[2])
    {"donor": setup_donor, "line": setup_line}.get(what, lambda w: sys.exit(check(w)))(work)
