#!/usr/bin/env python3
"""
§5.1 known-answer tests on synthetic run trees (tests/synth.py): every A2-A7 quantity, the prod4 window and two-state
numbers, a running segment cut mid-file, a missing file, a duplicated record, a continuation with a time offset, the
window override and the cache. Prints expected vs obtained, tolerance and PASS/FAIL; exit code = number of FAILs.

    ~/flucs_work/.venv/bin/python tests/test_synthetic.py [WORKDIR]   (default ~/flucs_work/runs/analysis/_tests)
"""
import json
import os
import shutil
import sys
import time

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import synth  # noqa: E402
from zp_analysis import io, stage_a  # noqa: E402
from zp_analysis.env import provenance_code  # noqa: E402

RES = []


def check(name, exp, got, tol, rel=False):
    if got is None or exp is None:
        ok = False
        d = np.nan
    elif isinstance(exp, (str, bool)) or isinstance(exp, list):
        ok = exp == got
        d = 0.0 if ok else np.nan
    else:
        d = abs(got - exp) / (abs(exp) if rel and exp != 0 else 1.0)
        ok = d <= tol
    RES.append(ok)
    e = exp if isinstance(exp, (str, list, bool)) else f"{exp:.10g}"
    g = got if isinstance(got, (str, list, bool)) or got is None else f"{got:.10g}"
    print(f"{'PASS' if ok else 'FAIL'}  {name:46s} expected {e!s:>22}  obtained {g!s:>22}  "
          f"{'rel' if rel else 'abs'} diff {d:.2e} (tol {tol:g})")


def run(path, work, **kw):
    prov = provenance_code()
    opts = dict(outdir=os.path.join(work, "out", os.path.basename(path) + kw.pop("tag", "")), prov=prov,
                analysis_git=prov["analysis_git"], date=io.now(), command="test_synthetic", window=None,
                include_running=False, force=False, pdf=False)
    opts.update(kw)
    D = stage_a.compute(path, opts)
    N, P = stage_a.numbers(D)
    stage_a.write(path, D, N, P, opts)
    return D, N, json.load(open(os.path.join(opts["outdir"], "numbers.json")))


def V(N, k, f="value"):
    return N[k][f]


def main():
    work = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/flucs_work/runs/analysis/_tests"))
    if os.path.exists(work):
        shutil.rmtree(work)
    root = synth.build(os.path.join(work, "synthetic"))

    # ============================================================ S1
    print("== S1: rotating streamer, continuation (donor t_state 1500)")
    D, N, J = run(os.path.join(root, "S1"), work)
    p = synth.S1
    w0, w1 = p["window"]
    check("S1 window from outcome.window", f"{w0:g},{w1:g}", f"{J['window'][0]:g},{J['window'][1]:g}", 0)
    check("S1 A1 donor t_state (time offset)", p["donor_t"], J["A1"]["donor_t_state"], 0)
    check("S1 A1 t range starts at 0 (reset time)", 0.0, J["A1"]["t_range_0d"][0], 0)
    check("S1 A1 segments", 20, J["A1"]["segments"], 0)
    tg = np.arange(w0, w1 + 1e-9, 0.1)
    check("S1 <Q/Q_MHD>", float(np.mean(1 + 0.5 * np.sin(2 * np.pi * tg / 7))), V(N, "Q_over_QMHD"), 1e-12)
    check("S1 <Q_es/Q_MHD> = 0.6 <Q>", 0.6 * V(N, "Q_over_QMHD"), V(N, "Q_es_over_QMHD"), 1e-12)
    check("S1 <E_turb> (20 + 2 sin(t/50))", float(np.mean(20 + 2 * np.sin(tg / 50))), V(N, "E_turb"), 1e-4)
    ca = synth.c_aligned_S1()
    el = float(synth.e_line_formula(ca[None, :], p["rho"])[0])
    check("S1 <E_line>", el, V(N, "E_line"), 1e-9, rel=True)
    check("S1 <E_xline> = 0.0225", 0.0225, V(N, "E_xline"), 1e-12)
    yy = np.linspace(0, 2 * np.pi, 200001)[:-1]
    B = p["b1"] * np.sin(yy) + p["a2"] * np.cos(2 * yy) + p["b2"] * np.sin(2 * yy) + p["b3"] * np.sin(3 * yy)
    dB = p["b1"] * np.cos(yy) - 2 * p["a2"] * np.sin(2 * yy) + 2 * p["b2"] * np.cos(2 * yy) + 3 * p["b3"] * np.cos(3 * yy)
    check("S1 <max_y B> (continuum max, grid 2e-3)", float(B.max()), V(N, "dbx_max"), 2e-3)
    check("S1 <-min_y B>", float(-B.min()), V(N, "dbx_negmin"), 2e-3)
    for k, a in ((1, p["b1"]), (2, np.hypot(p["a2"], p["b2"])), (3, p["b3"]), (4, 0.0)):
        check(f"S1 <2|c_{k}(B)|>", float(a), V(N, f"amp{k}_B"), 1e-12)
    check("S1 <2|c_1(upar)|> = 6 x 3", 18.0, V(N, "amp1_upar"), 1e-11)
    check("S1 |c1(upar)/c1(B)|", p["rho"], V(N, "ratio1_upar_B_abs"), 1e-12)
    check("S1 arg c1(upar)/c1(B)", p["theta"], V(N, "ratio1_upar_B_phase"), 1e-12)
    # phase
    sl, er = V(N, "phase_drift"), V(N, "phase_drift", "error")
    check("S1 phase drift v (within 3 sigma)", p["v"], sl, 3 * er)
    check("S1 phase diffusivity D (15 %)", p["D"], V(N, "phase_diffusivity"), 0.15, rel=True)
    check("S1 MSD exponent (diffusive: 1)", 1.0, V(N, "phase_diffusivity", "msd_exponent"), 0.15)
    for lag, tol in ((5.0, 0.10), (25.0, 0.15)):
        check(f"S1 rms phase increment over {lag:g}", float(np.sqrt(2 * p["D"] * lag + (p["v"] * lag) ** 2)),
              V(N, f"phase_inc_rms_{lag:g}"), tol, rel=True)
    s25, m25 = np.sqrt(2 * p["D"] * 25), p["v"] * 25
    pj = float(1 - norm.cdf((0.3 - m25) / s25) + norm.cdf((-0.3 - m25) / s25))
    nw = int(np.floor(w1 / 25) - np.ceil(w0 / 25))
    check(f"S1 frac of 25-windows |dphi| > 0.3 ({nw} windows, 3 sigma)", pj, V(N, "phase_frac_jump25"),
          3 * np.sqrt(pj * (1 - pj) / nw))
    # A6
    cB = J["numbers"]["A6_coeffs_B"]
    a_exp = [0.0, p["a2"]] + [0.0] * 6
    b_exp = [p["b1"], p["b2"], p["b3"]] + [0.0] * 5
    check("S1 A6 aligned a_k (k = 1..8, max err)", 0.0, float(np.max(np.abs(np.array(cB["a"]) - a_exp))), 1e-12)
    check("S1 A6 aligned b_k (k = 1..8, max err)", 0.0, float(np.max(np.abs(np.array(cB["b"]) - b_exp))), 1e-12)
    cU = J["numbers"]["A6_coeffs_upar"]
    check("S1 A6 upar a_1 = 18 sin 0.1", 18 * np.sin(0.1), cU["a"][0], 1e-11)
    check("S1 A6 upar b_1 = 18 cos 0.1", 18 * np.cos(0.1), cU["b"][0], 1e-11)
    ck2 = np.abs(ca[1:4]) ** 2
    check("S1 A6 half-period residual ratio", float(2 * np.abs(ca[2]) / np.sqrt(ck2.sum())), V(N, "A6_residual_rms_ratio"), 1e-10)
    check("S1 A6 even share", float(ck2[1] / ck2.sum()), V(N, "A6_even_share"), 1e-12)
    flat = np.abs(dB) < 0.1 * np.abs(dB).max()          # independent terrace calculation (analytic derivative)
    st = int(np.flatnonzero(~flat)[0])
    f = np.roll(flat, -st)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], f.astype(int), [0]])))
    ter = []
    for a, b in zip(edges[::2], edges[1::2]):
        idx = (np.arange(a, b) + st) % len(yy)
        ter.append((len(idx) * (yy[1] - yy[0]), float(B[idx].mean()), float(yy[idx[len(idx) // 2]])))
    ter.sort(key=lambda r: r[2])
    got = J["numbers"]["A6_terraces"]["value"]
    check("S1 A6 number of terraces", len(ter), len(got), 0)
    for (wd, val, yc), g in zip(ter, got):
        check(f"S1 A6 terrace at y {yc:.3f}: width", wd, g["width"], 2 * 2 * np.pi / 1024)
        check(f"S1 A6 terrace at y {yc:.3f}: <B>", val, g["value"], 2e-3)
    t1 = np.arange(0, p["T"] + 1e-9, 1.0)
    ph = synth.phi_S1(t1)
    m = (t1 >= w0) & (t1 <= w1)
    check("S1 A6 k2 coherence, streamer frame", 1.0, V(N, "A6_coherence_k2_streamer"), 1e-12)
    check("S1 A6 k2 coherence, lab frame", float(np.abs(np.mean(np.exp(2j * ph[m]))) ** 2), V(N, "A6_coherence_k2_lab"), 1e-12)
    check("S1 A6 phase identical to synthetic phi_1 (max, mod 2 pi)", 0.0,
          float(np.max(np.abs(np.angle(np.exp(1j * (D["phi1"] - ph)))))), 1e-12)
    # window override + cache
    D2, N2, J2 = run(os.path.join(root, "S1"), work, window=(200.0, 1200.0), tag="_win")
    check("S1 --window override recorded", "--window override", J2["window_source"], 0)
    check("S1 --window override used", "200,1200", f"{J2['window'][0]:g},{J2['window'][1]:g}", 0)
    D5, N5, J5 = run(os.path.join(root, "S1"), work, window=(5000.0, 9000.0), tag="_clip")
    check("S1 --window beyond the data is clipped to the last record", "5000,6000",
          f"{J5['window'][0]:g},{J5['window'][1]:g}", 0)
    check("S1 clipped window noted", True, any("clipped" in x for x in D5["meta"]["notes"]), 0)
    D3, _, _ = run(os.path.join(root, "S1"), work, window=(200.0, 1200.0), tag="_win")
    check("S1 cache hit on rerun", "hit", D3["meta"]["cache"], 0)
    os.utime(os.path.join(root, "S1", "t0300", "output.1d.nc"), (time.time() + 5, time.time() + 5))
    D4, _, _ = run(os.path.join(root, "S1"), work, window=(200.0, 1200.0), tag="_win")
    check("S1 cache recomputed after a file's mtime changed", "computed", D4["meta"]["cache"], 0)

    # ============================================================ S2
    print("== S2: two-level streamer, prod4 window, duplicate record, missing file, running segment cut mid-file")
    D, N, J = run(os.path.join(root, "S2"), work)
    check("S2 prod4 window (t_sat 0 -> t_s 50)", "50,1000", f"{J['window'][0]:g},{J['window'][1]:g}", 0)
    inv = {r["name"]: r for r in D["meta"]["inventory"]}
    check("S2 duplicate dropped (t0300 0d dup)", 1, inv["t0300"]["0d"]["dup"], 0)
    check("S2 0d records after de-dup", 10001, len(D["t0"]), 0)
    check("S2 missing output.1d.nc listed (t0500)", ["1d"], [x for x in inv["t0500"]["missing"] if x in ("0d", "1d")], 0)
    check("S2 note: output.1d.nc missing in t0500", True, "output.1d.nc missing in t0500" in " | ".join(D["meta"]["notes"]), 0)
    check("S2 1d records (one segment missing)", 901, len(D["t1"]), 0)
    notes = " | ".join(D["meta"]["notes"])
    check("S2 note: 1d gap before t0600", True, "t0600 1d: first record 501" in notes, 0)
    check("S2 note: running segment not read (default)", True, "t1100: no SEG_OK, not read" in notes, 0)
    tg = np.arange(50, 1000 + 1e-9, 0.1)
    check("S2 two-state T_H", 500.1, V(N, "two_state_T_H"), 1e-6)
    check("S2 two-state T_L", 450.0, V(N, "two_state_T_L"), 1e-6)
    check("S2 two-state f_high", 500.1 / 950.1, V(N, "two_state_f_high"), 1e-9)
    check("S2 two-state Q_H", 2.5, V(N, "two_state_Q_H"), 1e-8)
    check("S2 two-state Q_L", 0.5, V(N, "two_state_Q_L"), 1e-8)
    check("S2 two-state switches", 4, V(N, "two_state_switches"), 0)
    check("S2 two-state residences", ["H>150", "L150", "H150", "L300", "H>200"], V(N, "two_state_residences"), 0)
    lev = lambda t: np.select([(t >= a - 1e-9) & (t < b - 1e-9) for a, b, _ in synth.S2["sched"]],
                              [l for _, _, l in synth.S2["sched"]])
    t1 = np.arange(0, 1001.0)
    t1 = t1[(t1 <= 400) | (t1 > 500)]
    dg = np.interp(tg, t1, lev(t1).astype(float))
    check("S2 <max_y B> (two-level average)", float(dg.mean()), V(N, "dbx_max"), 1e-12)
    check("S2 n = round(<max_y B>)", int(round(dg.mean())), V(N, "n"), 0)
    check("S2 frac_near_n (~0: not integer-locked)", float(np.mean(np.abs(dg - round(dg.mean())) < 0.25)), V(N, "frac_near_n"), 1e-12)
    fr = J["numbers"]["A4_frac_near_int_dbx_max"]["value"]
    for n in (2, 4):
        check(f"S2 A4 occupation of level {n}", float(np.mean(np.abs(dg - n) < 0.25)), fr[str(n)], 1e-12)
    fr = J["numbers"]["A4_frac_near_int_dbx_negmin"]["value"]
    check("S2 A4 -min_y B occupation of 4", float(np.mean(np.abs(dg - 4) < 0.25)), fr["4"], 1e-12)
    Dr, Nr, Jr = run(os.path.join(root, "S2"), work, include_running=True, tag="_running")
    notes = " | ".join(Dr["meta"]["notes"])
    check("S2 --include-running: cut segment dropped", True, "t1100: running segment dropped" in notes, 0)
    check("S2 --include-running: same <Q/Q_MHD>", V(N, "Q_over_QMHD"), V(Nr, "Q_over_QMHD"), 0)

    # ============================================================ S3
    print(f"== S3: k_y = 2 complex OU amplitude (tau {synth.S3['tau']:g} -> |c_2|^2 correlation time {synth.S3['tau'] / 2:g})")
    D, N, J = run(os.path.join(root, "S3"), work)
    tm = synth.S3["tau"] / 2
    check("S3 A7 1/e time of |c_2|^2 (15 %)", tm, V(N, "A7_tau_e_k2"), 0.15, rel=True)
    check("S3 A7 tau_int of |c_2|^2 (15 %)", tm, V(N, "A7_tau_int_k2"), 0.15, rel=True)
    check("S3 A7 short-window flag (T = 9000)", False, N["A7_tau_int_k2"]["short_window"], 0)
    check("S3 A6 k2 coherence streamer frame ~ 0", 0.0, V(N, "A6_coherence_k2_streamer"), 0.02)
    check("S3 A6 k2 coherence lab frame ~ 0", 0.0, V(N, "A6_coherence_k2_lab"), 0.02)
    check("S3 <2|c_2|> = s sqrt(pi) (Rayleigh, E|c_2|^2 = s^2; 5 %)", synth.S3["s"] * np.sqrt(np.pi),
          V(N, "amp2_B"), 0.05, rel=True)
    nf = RES.count(False)
    print(f"\nsynthetic tests: {RES.count(True)} PASS, {nf} FAIL")
    return nf


if __name__ == "__main__":
    sys.exit(main())
