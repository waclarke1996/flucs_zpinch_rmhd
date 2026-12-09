#!/usr/bin/env python3
"""
Subcritical tooling: energy lost when a T2 donor state (nz = 512) is restarted on T1 (nz = 256: FLUCS copies the common
modes, |m_z| <= 85 of <= 170), at the continuation's kappa_beta (c = 1 + 1/kb weights dBpar). Box averages, w = 2 for
k_y > 0, mean line k_x = k_z = 0 separated (E_line), as campaign.subcrit_series.
Copy: flucs/zpinch_tools/subcrit/.   Usage: python subcrit_truncation.py STATE.nc KB [KB_DONOR]
"""
import sys
import numpy as np
from netCDF4 import Dataset

path, kb = sys.argv[1], float(sys.argv[2])
with Dataset(path) as ds:
    F = np.asarray(ds["fields_real"][:]) + 1j * np.asarray(ds["fields_imag"][:])
nf, nz, nx, hy = F.shape
mz = np.fft.fftfreq(nz, 1.0 / nz)[:, None, None]
mx = np.fft.fftfreq(nx, 1.0 / nx)[None, :, None]
my = np.arange(hy)[None, None, :]
kz, kx, ky = mz * 1.0, mx * 0.5, my * 1.0
sol = (np.abs(mz) <= nz // 3) & (np.abs(mx) <= nx // 3) & (my <= (2 * (hy - 1)) // 3)
w = np.where(my > 0, 2.0, 1.0) * sol
k2 = kx ** 2 + ky ** 2


def parts(c, sel):
    a2 = np.abs(F) ** 2
    ww = w * sel
    return np.array([0.5 * np.sum(ww * k2 * a2[0]), 0.5 * np.sum(ww * k2 * a2[1]), 0.5 * np.sum(ww * c * a2[2]),
                     0.5 * np.sum(ww * a2[3])])


line = (mx == 0) & (mz == 0)
keep = np.abs(mz) <= 85
for lab, kbv in [("kb_new", kb)] + ([("kb_donor", float(sys.argv[3]))] if len(sys.argv) > 3 else []):
    c = 1 + 1 / kbv
    full, kept = parts(c, np.ones_like(sol)), parts(c, keep)
    fl = parts(c, line)
    print(f"{path.split('/')[-3]} at {lab} = {kbv:.6g}: E full {full.sum():.4f} (line {fl.sum():.4f}), kept on T1 "
          f"{kept.sum():.4f}; lost {full.sum() - kept.sum():.3e} = {100 * (1 - kept.sum() / full.sum()):.4f} % "
          f"(parts lost {np.array2string(full - kept, precision=2)}); E_turb {full.sum() - fl.sum():.4f}")
