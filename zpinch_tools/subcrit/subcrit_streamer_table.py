#!/usr/bin/env python3
"""
Subcritical tooling (read-only): streamer properties of the prod4 runs with <max_y dBx> >= DBX_MAX over their
statistics window (t_sat and window from FINAL, else the last assess.log line). Per run: run id, kP, kb, tier, t_end,
t_sat, window, <max_y dBx>, <E_turb> (campaign.subcrit_series), and from zp_profiles line_y over the window:
  * phase phi(t) of dBx_ky1 (line_y coefficient -i ky Psi_ky1), unwrapped record to record (1d cadence): mean drift
    rate (OLS slope, rad per R/vA) and rms of phi(t + tau) - phi(t) for tau = 5 and 25 R/vA (rad; drift included);
    min |dBx_ky1| / median (a near-zero amplitude makes the unwrapped phase unreliable);
  * flank width: each record shifted in y so that its ky = 1 phase of dBx is zero (X_k -> X_k exp(-i k phi)), mean
    profile F(y) of d_y dBx = -d_y^2 Psi (all ky of the line), full width at half maximum of |F| around its positive
    and its negative peak (the two flanks of the mean streamer; pure ky = 1: 2 pi / 3 = 2.09);
  * for the record only: sqrt(<|upar_ky1|^2> / <|dBx_ky1|^2>) over the window.
No cadence or diagnostic change. Copy: flucs/zpinch_tools/subcrit/.
Usage: python subcrit_streamer_table.py [PROD4_DIR] > subcrit_streamer_table.txt
"""
import glob
import importlib.util
import json
import os
import re
import sys

import numpy as np

spec = importlib.util.spec_from_file_location(
    "campaign", os.path.expanduser("~/flucs_work/flucs/zpinch_tools/stage4a/campaign.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
C._imports()
from flucs.systems.zpinch_fourier.zpinch_readers import load_diag  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/flucs_work/runs/prod4")
RX = re.compile(r"t_sat ([0-9.]+|nan|inf), stats from ([0-9.]+) to ([0-9.]+)")


def window(run):
    for f in ("FINAL", "assess.log"):
        p = os.path.join(run, f)
        if os.path.exists(p):
            m = None
            for line in open(p, errors="replace"):
                m = RX.search(line) or m
            if m:
                return float(m.group(1)), float(m.group(2)), float(m.group(3)), f
    return None


def fwhm(y, F, sign):
    """full width at half maximum of |F| around the peak of sign * F (periodic grid y, uniform spacing)."""
    g = sign * F
    n = len(g)
    i0 = int(np.argmax(g))
    h = g[i0] / 2.0
    dy = y[1] - y[0]
    edges = []
    for step in (1, -1):                               # walk away from the peak until g drops below h
        for s in range(n):
            j, k = (i0 + s * step) % n, (i0 + (s + 1) * step) % n
            if g[k] < h:
                edges.append(s + (g[j] - h) / (g[j] - g[k]))
                break
    return dy * sum(edges) if len(edges) == 2 else np.nan


print(f"prod4 runs with <max_y dBx> >= {C.DBX_MAX} over the statistics window ({root}); phase of dBx_ky1 in rad, "
      f"drift in rad/(R/vA), widths in R (y), ratio = sqrt(<|upar_1|^2>/<|dBx_1|^2>)")
hdr = (f"{'run':14s} {'kP':>5s} {'kb':>6s} {'tier':4s} {'t_end':>6s} {'t_sat':>6s} {'window':>11s} {'<dBx>':>6s} "
       f"{'<E_turb>':>8s} {'drift':>9s} {'rms5':>6s} {'rms25':>6s} {'minA/med':>8s} {'w_flank+':>8s} {'w_flank-':>8s} "
       f"{'ratio':>6s}")
print(hdr)
skipped, below = [], []
for run in sorted(glob.glob(os.path.join(root, "P*"))):
    rid = os.path.basename(run)
    try:
        cfg = json.load(open(os.path.join(run, "point.json")))
        w = window(run)
        if w is None:
            skipped.append(f"{rid} (no t_sat / window)")
            continue
        t_sat, w0, w1, src = w
        sr = C.subcrit_series(run, cfg)
    except (SystemExit, Exception) as e:              # unfinished / missing data: listed, not fatal
        skipped.append(f"{rid} ({str(e)[:60]})")
        continue
    m = (sr["t"] >= w0 - 1e-6) & (sr["t"] <= w1 + 1e-6)
    mdbx = float(sr["dbx"][m].mean())
    if mdbx < C.DBX_MAX:
        below.append(rid)
        continue
    done = [x for x in C.seg_names(run) if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    t, d = load_diag([os.path.join(run, x, "output.1d.nc") for x in done], "zp_profiles")
    o = np.argsort(t, kind="stable")
    t, L = np.asarray(t)[o], np.asarray(d["line_y"])[o]
    ky = np.asarray(d["ky_line"], float)
    k = (t >= w0 - 1e-6) & (t <= w1 + 1e-6)
    t, L = t[k], L[k]
    i1 = int(np.argmin(np.abs(ky - 1.0)))
    x1 = -1j * ky[i1] * L[:, 1, i1]                    # dBx_ky1
    u1 = L[:, 3, i1]
    ph = np.unwrap(np.angle(x1))
    dt = float(np.median(np.diff(t)))
    drift = float(np.polyfit(t, ph, 1)[0])
    rms = [float(np.sqrt(np.mean((ph[int(round(tau / dt)):] - ph[:-int(round(tau / dt))]) ** 2))) for tau in (5, 25)]
    amin = float(np.abs(x1).min() / np.median(np.abs(x1)))
    # flank width: shift so that the ky = 1 phase of dBx is zero, mean of d_y dBx = -d_y^2 Psi = k^2 Psi
    y = np.arange(1024) * 2 * np.pi / 1024
    phi = np.angle(x1)
    Psh = L[:, 1, :] * np.exp(-1j * np.outer(phi, ky))
    wk = np.where(ky > 0, 2.0, 1.0) * ky ** 2
    F = np.real((Psh.mean(axis=0) * wk) @ np.exp(1j * np.outer(ky, y)))
    wp, wm = fwhm(y, F, 1), fwhm(y, F, -1)
    ratio = float(np.sqrt(np.mean(np.abs(u1) ** 2) / np.mean(np.abs(x1) ** 2)))
    print(f"{rid:14s} {cfg['kP']:5.3g} {cfg['kb']:6.4g} {cfg['tier']:4s} {sr['t'][-1]:6.0f} {t_sat:6.1f} "
          f"{w0:5.0f}-{w1:<5.0f} {mdbx:6.2f} {float(sr['E_turb'][m].mean()):8.2f} {drift:+9.2e} {rms[0]:6.3f} "
          f"{rms[1]:6.3f} {amin:8.3f} {wp:8.3f} {wm:8.3f} {ratio:6.2f}")
print(f"below {C.DBX_MAX} ({len(below)}): {' '.join(below)}")
print(f"skipped ({len(skipped)}): {'; '.join(skipped)}")
