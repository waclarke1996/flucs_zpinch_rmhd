#!/usr/bin/env python3
"""
Real-data regression of the Stage A outputs (numbers.json under OUT; run zp_report.py first).

§5.2 subcritical (every run of runs/subcrit_pilot): <Q/Q_MHD> +- error, <max_y dBx> +- error, n, frac_near_n, dbx_end,
     streamer_trend stat / last (slope, sigma, mean, window start), trend500 (slope, sigma) vs point.json outcome:
     PASS if relative difference <= 1e-9 (integers equal).
§5.3 prod4 (every run of runs/prod4) vs
     (a) f_analyse.py --t0 auto, unchanged, on symlinked copies (runs/analysis/_regression/f_analyse/<run>/analysis.txt,
         made by make_refs.sh): t0, <Q/Q_MHD> +- error, tau_int at the printed precision, and the two_state.stats line
         (f_high, T_H, T_L, f_cls, Q_H, Q_L, E_H, E_L, kx0/E (H, L), switches, every residence time) string-identical;
     (b) the run's assess.log FINAL line (t_sat, t_s, <Q/Q_MHD> +- error, switches) at its printed precision;
     (c) runs/monitor4b/final/<run>/analysis.txt (19 Nov, the 3 runs whose data then were already final);
     (d) runs/monitor4b/flux/flux_table.csv (make_flux_table, MSER window, 3 runs): Stage A's Q series on that table's
         window [t_avg_start, t_avg_end]; differences expected at the 1e-3 level (curvy3d summary path), listed.

    ~/flucs_work/.venv/bin/python tests/test_regression.py [--out ~/flucs_work/runs/analysis]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from zp_analysis import stats  # noqa: E402

R = os.path.expanduser("~/flucs_work/runs")


def rel(a, b):
    if a is None or b is None:
        return np.inf
    return abs(a - b) / max(abs(b), 1e-300)


def subcrit(out, lines):
    nf = 0
    lines.append("§5.2 subcritical: Stage A numbers.json vs point.json outcome (max relative difference over the "
                 "listed fields; PASS <= 1e-9)")
    hdr = f"{'run':16s} {'verdict':20s} {'<Q/Q_MHD>':>18s} {'<max_y dBx>':>18s} n frac_n  {'dbx_end':>8s}  " \
          f"{'Q rel':>7s} {'dbx rel':>7s} {'frac':>7s} {'end':>7s} {'st_stat':>7s} {'st_last':>7s} {'tr500':>7s} result"
    lines.append(hdr)
    for pj in sorted(glob.glob(f"{R}/subcrit_pilot/*/point.json")):
        oc = json.load(open(pj)).get("outcome")
        rid = os.path.basename(os.path.dirname(pj))
        nj = os.path.join(out, "subcrit_pilot", rid, "numbers.json")
        if not oc or not os.path.exists(nj):
            lines.append(f"{rid:16s} (no outcome or no numbers.json)")
            continue
        N = json.load(open(nj))["numbers"]
        v = lambda k, f="value": N[k][f]
        st = oc["streamer_trend"]
        d = dict(Q=max(rel(v("Q_over_QMHD"), oc["Q_over_QMHD"][0]), rel(v("Q_over_QMHD", "error"), oc["Q_over_QMHD"][1])),
                 dbx=max(rel(v("dbx_max"), oc["dbx_max"][0]), rel(v("dbx_max", "error"), oc["dbx_max"][1])),
                 frac=0.0 if oc["verdict"] == "decayed" and v("frac_near_n") is None else
                 rel(v("frac_near_n"), oc.get("frac_near_n")), end=rel(v("dbx_end"), oc["dbx_end"]))
        for tag in ("stat", "last"):
            k = f"streamer_trend_{tag}_slope"
            d["st_" + tag] = max(rel(v(k), st[tag]["slope"]), rel(v(k, "error"), st[tag]["sigma"]),
                                 rel(N[k]["mean"], st[tag]["mean"]), rel(N[k]["window"][0], st[tag]["window"][0]))
        d["tr500"] = max(rel(v("trend500_slope"), oc["trend500"]["slope"]),
                         rel(v("trend500_slope", "error"), oc["trend500"]["sigma"]))
        ok = all(x <= 1e-9 for x in d.values()) and v("n") == oc["n"]
        nf += not ok
        lines.append(f"{rid:16s} {oc['verdict']:20s} {oc['Q_over_QMHD'][0]:8.4f}+-{oc['Q_over_QMHD'][1]:.4f}  "
                     f"{oc['dbx_max'][0]:8.4f}+-{oc['dbx_max'][1]:.4f} {oc['n']} {oc.get('frac_near_n', float('nan')):.3f} "
                     f"{oc['dbx_end']:8.4f}  " + " ".join(f"{x:7.1e}" for x in d.values()) + f" {'PASS' if ok else 'FAIL'}")
    return nf


def parse_fa(path):
    """t0, <Q>, err, tau and the two-state line of an f_analyse analysis.txt."""
    txt = open(path).read()
    m = re.search(r"^t >= (\S+): <Q/Q_MHD> (\S+) \+- (\S+) \(tau_int (\S+)\)", txt, re.M)
    i = txt.find("two-state: run t-range")
    two = txt[i:].splitlines()[1].split() if i >= 0 else None
    return (float(m.group(1)), m.group(2), m.group(3), m.group(4)) if m else None, two


def ndec(s):
    return len(s.split(".")[1]) if "." in s else 0


def prod4(out, lines):
    nf = 0
    lines.append("\n§5.3 prod4 (a) vs f_analyse.py --t0 auto (fresh, unchanged code, on symlinked copies) and (b) vs "
                 "assess.log FINAL; values at the reference's printed precision")
    lines.append(f"{'run':14s} {'window':>13s} {'<Q/Q_MHD> (Stage A)':>24s} {'f_analyse':>18s} {'tau':>5s} "
                 f"{'two-state line':>15s} {'assess <Q>':>14s} sw   result")
    for nj in sorted(glob.glob(os.path.join(out, "prod4", "P*", "numbers.json"))):
        J = json.load(open(nj))
        rid, N = J["run_id"], J["numbers"]
        q, e, tau = N["Q_over_QMHD"]["value"], N["Q_over_QMHD"]["error"], N["Q_over_QMHD"]["tau_int"]
        msgs, ok = [], True
        ref = os.path.join(R, "analysis", "_regression", "f_analyse", rid, "analysis.txt")
        fa, two = parse_fa(ref) if os.path.exists(ref) else (None, None)
        if fa:
            t0, qs, es, taus = fa
            c = [abs(t0 - J["window"][0]) < 1e-6, abs(q - float(qs)) <= 0.5 * 10 ** -ndec(qs) + 1e-12,
                 abs(e - float(es)) <= 0.5 * 10 ** -ndec(es) + 1e-12, abs(tau - float(taus)) <= 0.5 * 10 ** -ndec(taus) + 1e-12]
            mine = (N.get("two_state_stats_line") or {}).get("value", "").split()
            ts_ok = two is not None and mine == two
            ok &= all(c) and ts_ok
            fa_s = f"{qs}+-{es}"
            ts_s = "identical" if ts_ok else "DIFFERS"
            if not ts_ok:
                msgs.append(f"two-state: mine {' '.join(mine[:14])} | ref {' '.join((two or [])[:14])}")
            if not all(c):
                msgs.append(f"f_analyse t0/Q/err/tau checks {c}")
        else:
            ok, fa_s, ts_s, taus = False, "missing", "-", "-"
        last = (J["A1"].get("assess_last") or "")
        m = re.search(r"t_sat (\S+), stats from (\S+) to \S+; <Q/Q_MHD> (\S+) \+- (\S+), switches (\d+)", last)
        if m:
            ca = [abs(J["t_sat"] - float(m.group(1))) <= 0.05 + 1e-9, abs(J["window"][0] - float(m.group(2))) < 1e-6,
                  abs(q - float(m.group(3))) <= 0.5e-3 + 1e-12, abs(e - float(m.group(4))) <= 0.5e-3 + 1e-12,
                  int(m.group(5)) == N["two_state_switches"]["value"]]
            ok &= all(ca)
            as_s = f"{m.group(3)}+-{m.group(4)}"
            sw = m.group(5)
            if not all(ca):
                msgs.append(f"assess checks {ca}: {last[-120:]}")
        else:
            as_s, sw = "(" + (last.split(": ", 1)[-1][:12] if last else "none") + ")", "-"
            msgs.append(f"assess.log last line without statistics: {last[-110:]}")
        nf += not ok
        lines.append(f"{rid:14s} {J['window'][0]:6.0f}-{J['window'][1]:6.0f} {q:12.6f}+-{e:9.6f} {fa_s:>18s} {taus:>5s} "
                     f"{ts_s:>15s} {as_s:>14s} {sw:>3s}  {'PASS' if ok else 'FAIL'}")
        for x in msgs:
            lines.append(f"    note: {x}")
    # (c) monitor4b/final
    lines.append("\n§5.3 (c) vs runs/monitor4b/final/<run>/analysis.txt (2026-11-19)")
    for ref in sorted(glob.glob(f"{R}/monitor4b/final/*/analysis.txt")):
        rid = os.path.basename(os.path.dirname(ref))
        J = json.load(open(os.path.join(out, "prod4", rid, "numbers.json")))
        fa, two = parse_fa(ref)
        mine = J["numbers"]["two_state_stats_line"]["value"].split()
        q, e = J["numbers"]["Q_over_QMHD"]["value"], J["numbers"]["Q_over_QMHD"]["error"]
        ok = mine == two and f"{q:.3f}" == fa[1] and f"{e:.3f}" == fa[2]
        nf += not ok
        lines.append(f"  {rid}: <Q/Q_MHD> {q:.3f}+-{e:.3f} vs {fa[1]}+-{fa[2]}; two-state line "
                     f"{'identical' if mine == two else 'DIFFERS'}  {'PASS' if ok else 'FAIL'}")
    # (d) flux_table.csv (MSER windows): information, not pass/fail
    lines.append("\n§5.3 (d) vs runs/monitor4b/flux/flux_table.csv (make_flux_table on curvy3d-format summaries, MSER "
                 "window; Stage A Q series averaged on the table's window). Information only.")
    rows = [r for r in csv.reader(l for l in open(f"{R}/monitor4b/flux/flux_table.csv") if not l.startswith("#"))]
    h = rows[0]
    for r in rows[1:]:
        d = dict(zip(h, r))
        z = np.load(os.path.join(out, "prod4", d["chain_id"], "cache", "stageA.npz"))
        t0, t1 = float(d["t_avg_start"]), float(d["t_avg_end"])
        tg = stats.grid(t0, t1)
        m, er, tau, _ = stats.mean_err(stats.on_grid(tg, z["t0"], z["Q"]))
        qm = float(d["Q_tot_over_QMHD"])
        em = float(d["Q_tot_err"]) / float(d["Q_tot"]) * qm
        lines.append(f"  {d['chain_id']}: window {t0:g}-{t1:g} ({d['flags'] or 'no flag'}): table {qm:.5f}+-{em:.5f} "
                     f"tau {float(d['tau_int']):.3f}; Stage A {m:.5f}+-{er:.5f} tau {tau * 0.1:.3f}; rel diff "
                     f"{rel(m, qm):.1e}")
    return nf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/flucs_work/runs/analysis"))
    a = ap.parse_args()
    lines = []
    n1 = subcrit(a.out, lines)
    n2 = prod4(a.out, lines)
    lines.append(f"\nregression: subcritical FAIL {n1}; prod4 FAIL {n2}")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.join(a.out, "_regression"), exist_ok=True)
    open(os.path.join(a.out, "_regression", "regression.txt"), "w").write(txt + "\n")
    return n1 + n2


if __name__ == "__main__":
    sys.exit(main())
