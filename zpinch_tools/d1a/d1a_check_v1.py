#!/usr/bin/env python3
"""
D1a verification of zp_envelopes on runs/d1a_test_V1 (REALTEST A2-T1-k8 t0500 state, reset_time; single-sample windows,
save = sample = 0.1; output.kytavg.nc: zp_envelopes default families + 1b vars, zp_streamer_kzkx, zp_kytransfer,
zp_profiles; output.kyenv.nc: zp_envelopes covering all solved modes; output.0d.nc: energy with invariants).
  4.1 independent numpy reference (direct trigonometric sums from the 3D state, explicit loops) vs the t = 0 record
  4.2 k_y = 1 projections of the family fluxes vs the paired zp_streamer_kzkx entries; fraction of the k_y = 1 transfers
  4.3 Parseval (all-mode output) vs zp_kytransfer turbulent comps/profiles
  4.4 conjugate handling: families (0, m_z) (and a few m_x > 0) vs real-space x-z averages of the filtered 3D fields
  1b  sum_kappa mean_y(corr_Phi_C), corr_Psi_C_re vs <Phi C>, <Psi C> of the state (line removed) and vs the energy
      diagnostic's curvature exchange (line added back from zp_profiles)
Usage: d1a_check_v1.py [RUN_DIR] [STATE]   (CPU, ~1-2 min, ~3 GB)
"""
import os
import sys

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.expanduser("~/flucs_work/flucs/src"))
from flucs.systems.zpinch_fourier.zpinch_readers import envelopes, load_diag  # noqa: E402

W = os.path.expanduser("~/flucs_work/runs")
RUN = sys.argv[1] if len(sys.argv) > 1 else f"{W}/d1a_test_V1"
STATE = sys.argv[2] if len(sys.argv) > 2 else f"{W}/stage4a/realtest/A2-T1-k8/t0500/state.nc"
NAMES = ("env_Phi", "env_dyPhi", "env_Psi", "env_dyPsi", "env_dBpar", "env_upar", "flux_Psi", "flux_upar_R",
         "flux_upar_M", "corr_Phi_C", "corr_Psi_C_re", "corr_Psi_C_im")
nfail = 0


def rep(name, err, tol):
    global nfail
    ok = err <= tol
    nfail += not ok
    print(f"  {name:62s} {err:9.2e} [{tol:.0e}] {'PASS' if ok else 'FAIL'}")


with Dataset(STATE) as ds:
    X = np.asarray(ds["fields_real"][:]) + 1j * np.asarray(ds["fields_imag"][:])
nf, nz, nx, hy = X.shape
Lx, Ly, Lz = 4 * np.pi, 2 * np.pi, 2 * np.pi
mz_p = np.rint(np.fft.fftfreq(nz) * nz).astype(int)
mx_p = np.rint(np.fft.fftfreq(nx) * nx).astype(int)
Kx, Ky, Kz = (nx - 1) // 3, (2 * (hy - 1) - 1) // 3, (nz - 1) // 3
dkx, dky, dkz = 2 * np.pi / Lx, 2 * np.pi / Ly, 2 * np.pi / Lz
iz_of = {m: i for i, m in enumerate(mz_p)}
ix_of = {m: i for i, m in enumerate(mx_p)}

E = envelopes(f"{RUN}/output.kytavg.nc")
A = envelopes(f"{RUN}/output.kyenv.nc")
print(f"records kytavg t = {np.round(E['t'], 5)}, n_samples {E['n_samples']}; kyenv t = {np.round(A['t'], 5)}")
print(f"M_x {E['M_x']} M_z {E['M_z']} ny_out {E['ny_out']} (all-mode: M_x {A['M_x']} M_z {A['M_z']}); "
      f"K = ({Kx}, {Ky}, {Kz})")
ny = E["ny_out"]
y = np.arange(ny) * Ly / ny
assert np.allclose(E["y"], y)


def fam_coeffs(mx, mz):
    """(4, 2Ky+1) coefficients for m_y = -Ky..Ky of family (m_x, m_z), explicit."""
    c = np.zeros((4, 2 * Ky + 1), complex)
    for my in range(-Ky, Ky + 1):
        if my >= 0:
            c[:, my + Ky] = X[:, iz_of[mz], ix_of[mx], my]
        else:
            c[:, my + Ky] = np.conj(X[:, iz_of[-mz], ix_of[-mx], -my])
    return c


kyv = np.arange(-Ky, Ky + 1) * dky
EXP = np.exp(1j * np.outer(kyv, y))      # (2Ky+1, ny): direct trigonometric sum


def ref_vars(mx, mz):
    c = fam_coeffs(mx, mz)
    P, S, B, U = (c[i] @ EXP for i in range(4))
    dP, dS = (1j * kyv * c[0]) @ EXP, (1j * kyv * c[1]) @ EXP
    C = (2j * kyv * c[2]) @ EXP
    ikx = 1j * mx * dkx
    a2 = lambda z: 2 * np.abs(z) ** 2  # noqa: E731
    return {"env_Phi": a2(P), "env_dyPhi": a2(dP), "env_Psi": a2(S), "env_dyPsi": a2(dS), "env_dBpar": a2(B),
            "env_upar": a2(U), "flux_Psi": 2 * (ikx * P * np.conj(S)).real,
            "flux_upar_R": 2 * (ikx * P * np.conj(U)).real, "flux_upar_M": 2 * (ikx * S * np.conj(B)).real,
            "corr_Phi_C": 2 * (np.conj(P) * C).real, "corr_Psi_C_re": 2 * (np.conj(S) * C).real,
            "corr_Psi_C_im": 2 * (np.conj(S) * C).imag}


def slot(D, mx, mz):
    return (mz + D["M_z"], mx)


# ---------------------------------------------------------------- 4.1
print("== 4.1 numpy reference (t = 0 record = REALTEST state; f4 storage)")
fams = [(mx, mz) for mz in range(-E["M_z"], E["M_z"] + 1) for mx in range(0, E["M_x"] + 1) if mx >= 1 or mz >= 1]
ref = {n: np.zeros((len(fams), ny)) for n in NAMES}
for i, (mx, mz) in enumerate(fams):
    r = ref_vars(mx, mz)
    for n in NAMES:
        ref[n][i] = r[n]
for n in NAMES:
    got = np.array([E[n][0][slot(E, mx, mz)] for mx, mz in fams])
    rep(f"{n} ({len(fams)} families) max|d|/max|ref|", np.abs(got - ref[n]).max() / np.abs(ref[n]).max(), 1e-6)
unused = [E[n][0][slot(E, 0, mz)] for n in NAMES for mz in range(-E["M_z"], 1)]
rep("unused slots (m_x = 0, m_z <= 0) all NaN (count of non-NaN)", float(np.sum(~np.isnan(unused))), 0)

# ---------------------------------------------------------------- 4.2
print("== 4.2 k_y = 1 projections vs zp_streamer_kzkx (paired entries), each record")
ts, S = load_diag(f"{RUN}/output.kytavg.nc", "zp_streamer_kzkx")
tk, K = load_diag(f"{RUN}/output.kytavg.nc", "zp_kytransfer")
assert np.allclose(ts, E["t"]) and np.allclose(tk, E["t"])
nzc, nxc = S["dBx_streamer_transfer_kzkx"].shape[1:]
e1 = np.exp(-1j * y)
for it in range(len(E["t"])):
    psi1 = 1j * K["dBx_profile"][it][1]          # dBx_profile = -i k_y Psi(0,0,k_y), k_y = 1
    u1 = K["upar_profile"][it][1]
    errs = {}
    tot = {"dBx": 0.0, "R": 0.0, "M": 0.0}
    for mx, mz in fams:
        if mx == 0:
            continue
        sl = slot(E, mx, mz)
        hat = {k: (E[v][it][sl] * e1).mean() for k, v in (("dBx", "flux_Psi"), ("R", "flux_upar_R"),
                                                          ("M", "flux_upar_M"))}
        fam = {"dBx": (np.conj(psi1) * (-1j) * hat["dBx"]).real,
               "R": (np.conj(u1) * (-1j) * hat["R"]).real,
               "M": -(np.conj(u1) * (-1j) * hat["M"]).real}
        for k, mp in (("dBx", "dBx_streamer_transfer_kzkx"), ("R", "upar_streamer_transfer_reynolds_kzkx"),
                      ("M", "upar_streamer_transfer_maxwell_kzkx")):
            m = S[mp][it]
            pair = m[mz % nzc, mx % nxc] + m[(-mz) % nzc, (-mx) % nxc]
            errs[k] = max(errs.get(k, 0.0), abs(fam[k] - pair) / np.abs(m).max())
            tot[k] += fam[k]
    for k, lab in (("dBx", "dBx"), ("R", "upar reynolds"), ("M", "upar maxwell")):
        rep(f"t={E['t'][it]:.4f} {lab}: family vs paired map entry / max|map|", errs[k], 1e-6)
    fr = {"dBx": tot["dBx"] / K["dBx_transfer"][it][0], "R": tot["R"] / K["upar_reynolds_transfer"][it][0],
          "M": tot["M"] / K["upar_maxwell_transfer"][it][0]}
    print(f"     fraction of the k_y = 1 transfer captured by |k_x| <= 4, |k_z| <= 6: dBx {fr['dBx']:.4f}, "
          f"reynolds {fr['R']:.4f}, maxwell {fr['M']:.4f}")
# aliasing of the q = 1 projection at ny_out = 2Ky + 1 (exact projection from the coefficients, t = 0)
amax, emax = 0.0, 0.0
for mx, mz in fams:
    if mx == 0:
        continue
    c = fam_coeffs(mx, mz)
    # exact (1/Ly) int flux_Psi e^{-iy} dy = 2 Re-part convolution at q = 1: sum_m (ikx P_m) conj(S_{m-1}) + c.c. part
    P, Sx = 1j * mx * dkx * c[0], c[1]
    ex = (P[1:] * np.conj(Sx[:-1])).sum() + np.conj((P[:-1] * np.conj(Sx[1:])).sum())   # coefficient of e^{+iy}
    grid = (E["flux_Psi"][0][slot(E, mx, mz)] * e1).mean()
    amax, emax = max(amax, abs(grid - ex)), max(emax, abs(ex))
print(f"     (q = 1 projection on the ny_out grid vs exact coefficient, flux_Psi, t = 0: max|d| / max|coef| "
      f"{amax / emax:.2e}; includes f4 storage)")

# ---------------------------------------------------------------- 4.3
print("== 4.3 Parseval (all-mode output) vs zp_kytransfer turbulent parts, each record")
assert np.allclose(A["t"], E["t"])
kx = A["kx"][None, :, None]
for it in range(len(A["t"])):
    ms = lambda v: np.nansum(np.nanmean(v, axis=-1))  # noqa: E731
    up = ms(A["env_dyPhi"][it] + kx**2 * A["env_Phi"][it])
    bp = ms(A["env_dyPsi"][it] + kx**2 * A["env_Psi"][it])
    db = ms(A["env_dBpar"][it])
    ua = ms(A["env_upar"][it])
    rep(f"t={A['t'][it]:.4f} <|u_perp|^2>_turb vs turb_alfvenic_comps[0]",
        abs(up / K["turb_alfvenic_comps"][it][0] - 1), 1e-6)
    rep(f"t={A['t'][it]:.4f} <|dB_perp|^2>_turb vs turb_alfvenic_comps[3]",
        abs(bp / K["turb_alfvenic_comps"][it][3] - 1), 1e-6)
    rep(f"t={A['t'][it]:.4f} <dBpar^2>_turb vs turb_dBpar_sq_profile[0]",
        abs(db / K["turb_dBpar_sq_profile"][it][0].real - 1), 1e-6)
    rep(f"t={A['t'][it]:.4f} <upar^2>_turb vs turb_upar_sq_profile[0]",
        abs(ua / K["turb_upar_sq_profile"][it][0].real - 1), 1e-6)

# ---------------------------------------------------------------- 4.4
print("== 4.4 conjugate handling: real-space x-z averages of the filtered 3D fields (t = 0)")
kxp = (mx_p * dkx)[None, :, None]
mys = np.arange(ny // 2 + 1)
kyp = (mys * dky)[None, None, :]


def real_fields(mx, mz):
    sp = (mz_p[:, None] == mz) & (mx_p[None, :] == mx)
    sn = (mz_p[:, None] == -mz) & (mx_p[None, :] == -mx)
    H = np.zeros((4, nz, nx, ny // 2 + 1), complex)
    H[:, :, :, : Ky + 1] = X[:, :, :, : Ky + 1] * (sp | sn)[None, :, :, None]
    Hq = np.zeros_like(H[1])
    Hq[:, :, : Ky + 1] = X[1, :, :, : Ky + 1] * (1j * sp - 1j * sn)[:, :, None]
    rl = lambda h: np.fft.irfftn(h, s=(nz, nx, ny), axes=(-3, -2, -1), norm="forward")  # noqa: E731
    Phi, Psi, B, U = (rl(H[i]) for i in range(4))
    dxPhi, dxPsi, dyPhi, dyPsi = rl(1j * kxp * H[0]), rl(1j * kxp * H[1]), rl(1j * kyp * H[0]), rl(1j * kyp * H[1])
    C = rl(2j * kyp * H[2])
    Psq = rl(Hq)
    m = lambda a: a.mean(axis=(0, 1))  # noqa: E731
    return {"env_Phi": m(Phi**2), "env_dyPhi": m(dyPhi**2), "env_Psi": m(Psi**2), "env_dyPsi": m(dyPsi**2),
            "env_dBpar": m(B**2), "env_upar": m(U**2), "flux_Psi": m(dxPhi * Psi), "flux_upar_R": m(dxPhi * U),
            "flux_upar_M": m(dxPsi * B), "corr_Phi_C": m(Phi * C), "corr_Psi_C_re": m(Psi * C),
            "corr_Psi_C_im": m(Psq * C)}


for mx, mz in [(0, mz) for mz in range(1, E["M_z"] + 1)] + [(1, -3), (3, 0), (8, 6), (8, -6)]:
    r = real_fields(mx, mz)
    sc = max(np.abs(r[n]).max() for n in NAMES[:6])
    err = max(np.abs(E[n][0][slot(E, mx, mz)] - r[n]).max() / sc for n in NAMES)
    rep(f"family (m_x, m_z) = ({mx}, {mz}): all 12 variables, max|d| / max env", err, 1e-6)

# ---------------------------------------------------------------- 1b
print("== 1b curvature correlations (all-mode output)")
w = np.where(np.arange(hy) > 0, 2.0, 1.0)[None, None, :]
line = (mx_p[None, :, None] == 0) & (mz_p[:, None, None] == 0)
kyh = (np.arange(hy) * dky)[None, None, :]
Cst = 2j * kyh * X[2]
solved = (np.abs(mz_p)[:, None, None] <= Kz) & (np.abs(mx_p)[None, :, None] <= Kx) & (np.arange(hy) <= Ky)
PhiC = (w * (np.conj(X[0]) * Cst).real * solved * ~line).sum()
PsiC = (w * (np.conj(X[1]) * Cst).real * solved * ~line).sum()
ms = lambda v: np.nansum(np.nanmean(v, axis=-1))  # noqa: E731
rep("t=0 sum_kappa mean_y corr_Phi_C vs <Phi C>_turb from the state", abs(ms(A["corr_Phi_C"][0]) / PhiC - 1), 1e-6)
rep("t=0 sum_kappa mean_y corr_Psi_C_re vs <Psi C>_turb from the state", abs(ms(A["corr_Psi_C_re"][0]) / PsiC - 1),
    1e-6)
t0, en = load_diag(f"{RUN}/output.0d.nc", "energy")
tp, pr = load_diag(f"{RUN}/output.kytavg.nc", "zp_profiles")
kyl = np.asarray(pr["ky_line"], float)
for it in range(len(A["t"])):
    j = int(np.argmin(abs(t0 - A["t"][it])))
    ly = pr["line_y"][it]                         # (field, ky_line): Phi, Psi, dBpar, upar on k_x = k_z = 0
    wl = np.where(kyl > 0, 2.0, 1.0)
    lineC = lambda f: (wl * (np.conj(ly[f]) * 2j * kyl * ly[2]).real).sum()  # noqa: E731
    PhiC_full = ms(A["corr_Phi_C"][it]) + lineC(0)
    PsiC_full = ms(A["corr_Psi_C_re"][it]) + lineC(1)
    ex_u = 0.5 * (en["zplus_exch"][j] + en["zminus_exch"][j])
    ex_d = 0.5 * (en["zplus_exch"][j] - en["zminus_exch"][j])
    rep(f"t={A['t'][it]:.4f} (zplus_exch + zminus_exch)/2 = -<Phi C> (families + line), |t0d-t| "
        f"{abs(t0[j] - A['t'][it]):.0e}", abs(-PhiC_full / ex_u - 1), 1e-6)
    rep(f"t={A['t'][it]:.4f} (zplus_exch - zminus_exch)/2 = -<Psi C> (families + line)", abs(-PsiC_full / ex_d - 1),
        1e-6)
print(f"V1 checks: {nfail} FAIL")
