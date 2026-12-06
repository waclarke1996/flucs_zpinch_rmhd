#!/usr/bin/env python3
"""
Subcritical tooling, test 5 (CPU): prod4 behaviour unchanged. The same `make` (5 cases) and `lanes` commands with the
zpinch campaign.py (OLD, e.g. `git show zpinch:zpinch_tools/stage4a/campaign.py`) and the branch campaign.py (NEW,
CAMPAIGN_PY) must write byte-identical input.toml / point.json files and queue entries, and the same lane.cfg up to
the root path. run.sh copies (chain_run.sh) differ by design (new chain_run.sh) and are not compared.
Folders WORK/old/cN and WORK/new/cN (same names: run_id defaults to the folder name).
Copy: flucs/zpinch_tools/subcrit/.   Usage: python subcrit_t5_identical.py WORK OLD_CAMPAIGN_PY
"""
import filecmp
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subcrit_common as sc  # noqa: E402

CASES = ["--point P04B09", "--point P09B02", "--point P10B05 --t-end 300",
         "--kP 0.8 --kb 1.6 --tier T1 --grid 48,24,48 --nu-perp 1e-6 --cadence test --seg 10 --t-end 30 --auto-extend",
         "--kP 2.26 --kb 0.28 --tier T2 --run-id X1 --seg 50 --t-end 200"]
LANES = "--only P04B09,P09B02 --workers h200:1,rtx:1"


def files(root, names=("input.toml", "point.json")):
    return sorted(os.path.relpath(p, root) for n in names for p in glob.glob(os.path.join(root, "**", n),
                                                                              recursive=True))


def main(work, old):
    R = sc.Report("test 5 (prod4 make / lanes unchanged)")
    new = sc.CAMPAIGN
    speed = os.path.join(os.path.dirname(new), "speed.txt")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CAMPAIGN_TEST")}
    for side in ("old", "new"):
        os.makedirs(os.path.join(work, side))
    for i, c in enumerate(CASES, 1):
        rc = [subprocess.run([sc.VENV_PY, camp, "make", f"c{i}", *c.split()], cwd=os.path.join(work, side), env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
              for side, camp in (("old", old), ("new", new))]
        R.check(f"make case {i} runs with both", rc == [0, 0], f"{c}: rc {rc}")
    fo, fn = files(os.path.join(work, "old")), files(os.path.join(work, "new"))
    diff = [f for f in fn if not filecmp.cmp(os.path.join(work, "old", f), os.path.join(work, "new", f), shallow=False)]
    R.check("make: same file list, input.toml / point.json byte-identical", fo == fn and not diff,
            f"{sum(f.endswith('input.toml') for f in fn)} input.toml, {sum(f.endswith('point.json') for f in fn)} "
            f"point.json; differing {diff}")
    rs = [i for i in range(1, len(CASES) + 1) if not filecmp.cmp(os.path.join(work, "old", f"c{i}", "run.sh"),
                                                                 os.path.join(work, "new", f"c{i}", "run.sh"), False)]
    R.info(f"run.sh differs (expected: new chain_run.sh) in cases {rs}")
    for side, camp in (("old", old), ("new", new)):
        subprocess.run([sc.VENV_PY, camp, "lanes", os.path.join(work, "lanes_" + side), "--speed", speed,
                        *LANES.split()], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    lo, ln = (os.path.join(work, "lanes_" + s) for s in ("old", "new"))
    q = [sorted(os.path.relpath(p, r) for p in glob.glob(os.path.join(r, "queue", "**"), recursive=True)
                if os.path.isfile(p)) for r in (lo, ln)]
    R.check("lanes: same queue entries", q[0] == q[1] and len(q[1]) > 0, f"{len(q[1])} entries")
    fo, fn = files(lo), files(ln)
    diff = [f for f in fn if not filecmp.cmp(os.path.join(lo, f), os.path.join(ln, f), shallow=False)]
    R.check("lanes: input.toml / point.json byte-identical", fo == fn and not diff and len(fn) > 0,
            f"{len(fn)} files; differing {diff}")
    for g in ("h200", "rtx"):
        a = [open(p).read().replace(lo, "ROOT") for p in glob.glob(os.path.join(lo, "workers", f"*-{g}", "lane.cfg"))]
        b = [open(p).read().replace(ln, "ROOT") for p in glob.glob(os.path.join(ln, "workers", f"*-{g}", "lane.cfg"))]
        R.check(f"lanes: lane.cfg {g} identical up to the root path", a == b and len(a) == 1, repr(b)[:120])
    return R.done(os.path.join(work, "result.txt"))


if __name__ == "__main__":
    sys.exit(main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])))
