#!/usr/bin/env python3
"""
D1a CPU self-test of ZPEnvelopesDiag.sample() (login node, numpy in place of cupy): a random 2/3-dealiased state on
a tiny padded grid; for every family the window mean of one sample is compared with a brute-force real-space
x-z average of the 3D fields filtered to that family (irfftn on (nz, nx, ny_out)), for all 12 variables.
Also: Parseval sums over all families vs real-space box averages of the turbulent part.
Usage: d1a_cpu_selftest.py   (prints max relative errors; PASS if <= 1e-12)
"""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.expanduser("~/flucs_work/flucs/src"))
import flucs.systems.zpinch_fourier.zpinch_runtime_diags as M  # noqa: E402

M.cp = np  # CPU


def make_case(nx, ny, nz, Lx, Ly, Lz, kx_max, kz_max, ny_out, rng):
    s = types.SimpleNamespace()
    s.kx = 2 * np.pi * nx * np.fft.fftfreq(nx) / Lx
    s.kz = 2 * np.pi * nz * np.fft.fftfreq(nz) / Lz
    hy = ny // 2 + 1
    s.half_tuple = (nz, nx, hy)
    nxu, nyu, nzu = (2 * nx) // 3, (2 * ny) // 3, (2 * nz) // 3   # not used: mask from K below
    Kx, Ky, Kz = (nx - 1) // 3, (ny - 1) // 3, (nz - 1) // 3
    r = rng.standard_normal((4, nz, nx, ny))
    X = np.fft.rfftn(r, axes=(1, 2, 3), norm="forward")
    mz = np.rint(s.kz * Lz / (2 * np.pi)).astype(int)
    mx = np.rint(s.kx * Lx / (2 * np.pi)).astype(int)
    my = np.arange(hy)
    mask = (np.abs(mz)[:, None, None] <= Kz) & (np.abs(mx)[None, :, None] <= Kx) & (my[None, None, :] <= Ky)
    mask &= ~((mx[None, :, None] == 0) & (my[None, None, :] == 0))     # k_perp = 0 modes are zero
    X *= mask
    s.get_fields = lambda: X
    g = types.SimpleNamespace(Kx=Kx, Ky=Ky, Kz=Kz, dkx=2 * np.pi / Lx, dky=2 * np.pi / Ly, dkz=2 * np.pi / Lz,
                              Lx=Lx, Ly=Ly, Lz=Lz)
    d = object.__new__(M.ZPEnvelopesDiag)
    d.vars = {}
    d.system = s
    type(d).grid = property(lambda self: g)
    d.kx_max, d.kz_max, d.ny_out = kx_max, kz_max, ny_out
    d.variables = list(M.ZPEnvelopesDiag.base_names + M.ZPEnvelopesDiag.extra_names)
    d.init_vars()
    return d, X, mz, mx, g


def brute(X, mz, mx, g, fmz, fmx, ny_out):
    """real-space family fields on (nz, nx, ny_out), x-z averages of the 12 products, as functions of y."""
    nz, nx, hy = X.shape[1:]
    Ky = g.Ky
    sp = (mz[:, None] == fmz) & (mx[None, :] == fmx)
    sn = (mz[:, None] == -fmz) & (mx[None, :] == -fmx)
    sel = sp | sn
    H = np.zeros((4, nz, nx, ny_out // 2 + 1), complex)
    H[:, :, :, : Ky + 1] = X[:, :, :, : Ky + 1] * sel[None, :, :, None]
    kx = (mx * g.dkx)[None, :, None]
    ky = (np.arange(ny_out // 2 + 1) * g.dky)[None, None, :]
    real = lambda A: np.fft.irfftn(A, s=(nz, nx, ny_out), axes=(-3, -2, -1), norm="forward")  # noqa: E731
    Phi, Psi, B, u = (real(H[i]) for i in range(4))
    dxPhi, dxPsi = real(1j * kx * H[0]), real(1j * kx * H[1])
    dyPhi, dyPsi = real(1j * ky * H[0]), real(1j * ky * H[1])
    C = real(2j * ky * H[2])
    # 2 Im[Psi_k* C_k] = 2 Re[(i Psi_k)* C_k]: Psi with the kappa member x i and the partner member x (-i)
    Hq = np.zeros_like(H[1])
    Hq[:, :, : Ky + 1] = X[1, :, :, : Ky + 1] * (1j * sp - 1j * sn)[:, :, None]
    Psiq = real(Hq)
    m = lambda a: a.mean(axis=(0, 1))  # noqa: E731
    return {"env_Phi": m(Phi**2), "env_dyPhi": m(dyPhi**2), "env_Psi": m(Psi**2), "env_dyPsi": m(dyPsi**2),
            "env_dBpar": m(B**2), "env_upar": m(u**2), "flux_Psi": m(dxPhi * Psi), "flux_upar_R": m(dxPhi * u),
            "flux_upar_M": m(dxPsi * B), "corr_Phi_C": m(Phi * C), "corr_Psi_C_re": m(Psi * C),
            "corr_Psi_C_im": m(Psiq * C)}


def main():
    rng = np.random.default_rng(1)
    worst = 0.0
    for case in [dict(nx=24, ny=12, nz=18, Lx=4 * np.pi, Ly=2 * np.pi, Lz=2 * np.pi, kx_max=2.0, kz_max=3.0, ny_out=-1),
                 dict(nx=24, ny=12, nz=18, Lx=4 * np.pi, Ly=2 * np.pi, Lz=2 * np.pi, kx_max=99., kz_max=99., ny_out=16),
                 dict(nx=18, ny=18, nz=12, Lx=2 * np.pi, Ly=2 * np.pi, Lz=4 * np.pi, kx_max=99., kz_max=99., ny_out=-1)]:
        d, X, mz, mx, g = make_case(**case, rng=rng)
        d.sample()
        d.sample()   # window of 2 identical samples: mean = value
        res = {nm: a / d._count for nm, a in zip(d.names, d._acc)}
        nz_d, nx_d, ny = d.dense_shape
        fz = (d.slot // nx_d) - d.Mz
        fx = d.slot % nx_d
        err = {}
        for i, (a, b) in enumerate(zip(fz, fx)):
            ref = brute(X, mz, mx, g, a, b, ny)
            for nm, v in ref.items():
                sc = max(np.abs(ref["env_Phi"]).max(), np.abs(v).max(), 1e-300)
                err[nm] = max(err.get(nm, 0.0), np.abs(res[nm][i] - v).max() / sc)
        # extra identity for _im: (_re)^2 + (_im)^2 = 4 |Psi|^2 |C|^2
        A = d.family_lines(X)
        f = np.fft.ifft(np.stack([A[1], 2.0 * d.iky * A[2]]), axis=-1, norm="forward")
        lhs = res["corr_Psi_C_re"] ** 2 + res["corr_Psi_C_im"] ** 2
        rhs = 4 * (np.abs(f[0]) ** 2) * (np.abs(f[1]) ** 2)
        err["corr_Psi_C_im (identity)"] = np.abs(lhs - rhs).max() / rhs.max()
        # Parseval (full coverage cases): sum_kappa mean_y vs real-space box averages of the turbulent part
        if d.Mx == g.Kx and d.Mz == g.Kz:
            nz, nx, hy = X.shape[1:]
            turb = ~((mz[:, None, None] == 0) & (mx[None, :, None] == 0)) * np.ones((1, 1, hy))
            Xt = X * turb
            kx = (mx * g.dkx)[None, :, None]
            ky = (np.arange(hy) * g.dky)[None, None, :]
            ny_p = 2 * (hy - 1)
            real = lambda A_: np.fft.irfftn(A_, s=(nz, nx, ny_p), axes=(-3, -2, -1), norm="forward")  # noqa: E731
            u2 = (real(1j * ky * Xt[0]) ** 2 + real(1j * kx * Xt[0]) ** 2).mean()
            b2 = (real(1j * ky * Xt[1]) ** 2 + real(1j * kx * Xt[1]) ** 2).mean()
            B2, U2 = (real(Xt[2]) ** 2).mean(), (real(Xt[3]) ** 2).mean()
            PC = (real(Xt[0]) * real(2j * ky * Xt[2])).mean()
            kxf = (fx * g.dkx)[:, None]
            S = lambda nm: res[nm].mean(axis=-1)  # noqa: E731
            par = {"uperp": ((res["env_dyPhi"] + kxf**2 * res["env_Phi"]).mean(-1).sum(), u2),
                   "bperp": ((res["env_dyPsi"] + kxf**2 * res["env_Psi"]).mean(-1).sum(), b2),
                   "dBpar": (S("env_dBpar").sum(), B2), "upar": (S("env_upar").sum(), U2),
                   "Phi C": (S("corr_Phi_C").sum(), PC)}
            for k, (a, b) in par.items():
                err[f"Parseval {k}"] = abs(a - b) / abs(b)
        print(f"case {case['nx']}x{case['ny']}x{case['nz']} Lx={case['Lx']:.3f} M=({d.Mx},{d.Mz}) "
              f"n_fam={d.n_fam} ny_out={ny}")
        for k, v in err.items():
            print(f"  {k:28s} {v:9.2e}")
        worst = max(worst, max(err.values()))
    print(f"worst {worst:.2e}  {'PASS' if worst <= 1e-12 else 'FAIL'} [1e-12]")


if __name__ == "__main__":
    main()
