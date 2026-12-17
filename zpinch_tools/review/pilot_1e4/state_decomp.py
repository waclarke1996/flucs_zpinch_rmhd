#!/usr/bin/env python3
"""
Energy of a FLUCS Z-pinch state.nc by field, by k_x / k_y / k_z = 0 or not, and its largest modes (read-only).
    python state_decomp.py STATE.nc KB [--top 12] [--json FILE]
E = 1/2 sum_k w [k_perp^2 (|Phi|^2 + |Psi|^2) + c |dBpar|^2 + |upar|^2], w = 2 for k_y > 0, c = 1 + 1/kb (DIAGNOSTICS 0).
Checked against the energy diagnostic's last record (same segment folder).
"""
import argparse
import json
import os

import numpy as np
from netCDF4 import Dataset

F = ("Phi", "Psi", "dBpar", "upar")


def energy_density(path, kb, Lx=4 * np.pi, Ly=2 * np.pi, Lz=2 * np.pi):
    """(e[4, nz, nx, nhy], kz, kx, ky): energy per stored mode, w included."""
    with Dataset(path) as d:
        a2 = np.asarray(d["fields_real"][:]) ** 2 + np.asarray(d["fields_imag"][:]) ** 2
        t = float(d["current_time"][...])
    _, nz, nx, nhy = a2.shape
    kz = np.fft.fftfreq(nz, 1.0 / nz) * 2 * np.pi / Lz
    kx = np.fft.fftfreq(nx, 1.0 / nx) * 2 * np.pi / Lx
    ky = np.arange(nhy) * 2 * np.pi / Ly
    kp2 = kx[:, None] ** 2 + ky[None, :] ** 2
    w = np.where(ky > 0, 2.0, 1.0)
    fac = [kp2, kp2, np.full_like(kp2, 1 + 1 / kb), np.ones_like(kp2)]
    for i in range(4):
        a2[i] *= 0.5 * (fac[i] * w)[None]
    return a2, kz, kx, ky, t


def decompose(path, kb, top=12):
    e, kz, kx, ky, t = energy_density(path, kb)
    E = float(e.sum())
    out = dict(t=t, E=E, by_field={f: float(e[i].sum()) for i, f in enumerate(F)})
    zx, zy, zz = kx == 0, ky == 0, kz == 0
    cls = {}
    for nz_, sz in (("kz=0", zz), ("kz!=0", ~zz)):
        for nx_, sx in (("kx=0", zx), ("kx!=0", ~zx)):
            for ny_, sy in (("ky=0", zy), ("ky!=0", ~zy)):
                s = e[:, sz][:, :, sx][:, :, :, sy]
                cls[f"{nx_},{ny_},{nz_}"] = [float(s[i].sum()) for i in range(4)]
    out["classes"] = cls
    out["kx=0"], out["ky=0"], out["kz=0"] = (float(e[:, :, zx].sum()), float(e[..., zy].sum()), float(e[:, zz].sum()))
    idx = np.argsort(e.ravel())[::-1][:top]
    out["top"] = []
    for j in idx:
        f, iz, ix, iy = np.unravel_index(j, e.shape)
        out["top"].append(dict(field=F[f], kx=float(kx[ix]), ky=float(ky[iy]), kz=float(kz[iz]), e=float(e[f, iz, ix, iy]),
                               frac=float(e[f, iz, ix, iy] / E)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("kb", type=float)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--json")
    a = ap.parse_args()
    r = decompose(a.state, a.kb, a.top)
    with Dataset(os.path.join(os.path.dirname(a.state), "output.0d.nc")) as d:
        g = d[sorted(d.groups, key=int)[-1]]
        r["E_0d_last"] = float(g["energy/E"][-1])
        for k in ("E_uperp", "E_bperp", "E_dbpar", "E_upar", "E_kx0", "E_kz0"):
            r["0d_" + k] = float(g["energy/" + k][-1])
    print(json.dumps(r, indent=1))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
