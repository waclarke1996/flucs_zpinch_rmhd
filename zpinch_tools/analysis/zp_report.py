#!/usr/bin/env python3
"""
zp_report.py -- Stage A analysis of FLUCS Z-pinch runs (zpinch_docs/ANALYSIS.md).

    python zp_report.py ROOT_OR_RUN [--runs PREFIX,...] [--stage A] [--what runs,campaign] [--window t0,t1]
                        [--include-running] [--force] [--jobs N] [--pdf] [--out ~/flucs_work/runs/analysis]

ROOT_OR_RUN: a campaign root (folders with point.json and t????/ segments, e.g. runs/subcrit_pilot) or one run.
Outputs: OUT/<campaign>/<run_id>/{figs,data,cache}/, numbers.json, README.txt; with a root also
OUT/<campaign>/_campaign/. Never writes inside ROOT. Interpreter: ~/flucs_work/.venv/bin/python (CPU).
"""
import argparse
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from zp_analysis import campaign_report, io, stage_a  # noqa: E402
from zp_analysis.env import provenance_code  # noqa: E402


def _one(run, opts):
    t = time.time()
    try:
        rid, N, fl = stage_a.analyse_run(run, opts)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return rid, None, time.time() - t, rss, len(fl)
    except Exception:
        return os.path.basename(run), traceback.format_exc(limit=6), time.time() - t, 0.0, 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--runs", default="", help="comma-separated run-id prefixes")
    ap.add_argument("--stage", default="A")
    ap.add_argument("--what", default="runs,campaign", help="runs and/or campaign")
    ap.add_argument("--window", default="", help="t0,t1: override every run's statistics window (recorded)")
    ap.add_argument("--include-running", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignore the cache")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--out", default=os.path.expanduser("~/flucs_work/runs/analysis"))
    a = ap.parse_args(argv)
    if a.stage.upper() != "A":
        raise SystemExit(f"stage {a.stage}: only Stage A is implemented (B and C after Will's go-ahead; ANALYSIS.md)")
    root, runs = io.discover_runs(a.root, [p for p in a.runs.split(",") if p] or None)
    camp = os.path.basename(root)
    single = os.path.exists(os.path.join(os.path.abspath(a.root), "point.json"))
    camp_out = os.path.join(os.path.abspath(os.path.expanduser(a.out)), camp)
    for r in runs:
        if os.path.commonpath([os.path.abspath(camp_out), r]) == r or \
                os.path.commonpath([os.path.abspath(camp_out), root]) == root:
            raise SystemExit("refusing: output tree inside a campaign root / run folder")
    prov = provenance_code()
    base = dict(include_running=a.include_running, force=a.force, pdf=a.pdf, prov=prov,
                analysis_git=prov["analysis_git"], date=io.now(),
                command=" ".join([os.path.basename(sys.executable)] + sys.argv),
                window=tuple(float(x) for x in a.window.split(",")) if a.window else None)
    what = set(a.what.split(","))
    t0 = time.time()
    fails = []
    if "runs" in what:
        print(f"{camp}: {len(runs)} runs -> {camp_out}  (jobs {a.jobs})", flush=True)
        jobs = []
        with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            for r in runs:
                opts = dict(base, outdir=os.path.join(camp_out, os.path.basename(r)))
                jobs.append(ex.submit(_one, r, opts))
            for f in as_completed(jobs):
                rid, err, dt, rss, nf = f.result()
                if err:
                    fails.append(rid)
                    print(f"  FAIL {rid} ({dt:.0f} s)\n{err}", flush=True)
                else:
                    print(f"  ok   {rid}: {dt:.1f} s, max RSS {rss:.0f} MB, {nf} figures", flush=True)
    if "campaign" in what and not single:
        st = f"{camp}  campaign  analysis {base['analysis_git']}  {base['date']}"
        w = campaign_report.campaign_outputs(root, camp_out, os.path.abspath(os.path.expanduser(a.out)), st, a.pdf)
        print(f"  campaign: {', '.join(w)}")
    ch = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    print(f"{camp}: wall {time.time() - t0:.0f} s; max RSS of one worker {ch:.0f} MB; failures {len(fails)} "
          f"{' '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
