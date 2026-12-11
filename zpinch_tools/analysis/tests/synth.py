"""
Synthetic run trees in the FLUCS layout (tests only): RUN/point.json, RUN/tNNNN/{input.toml, output.0d.nc,
output.1d.nc, SEG_OK}, groups "0" with time / dt and the diagnostic subgroups energy, zp_scalars, zp_profiles
(line_x / line_y stored as _real / _imag), as read by flucs...zpinch_readers.

S1  continuation (donor t_state 1500, times from 0), subcritical, 0..6000: a fixed streamer-frame profile with known
    a_k, b_k (k = 1..3) rotated by phi_1(t) = phi0 + v t + sqrt(2 D) W(t); u_par = 6 e^{0.1 i} x B coefficients;
    E_turb = 20 + 2 sin(t/50); known x-line; Q = 1 + 0.5 sin(2 pi t / 7).
S2  prod4-type, 0..1000 in 10 segments: two-level streamer (max_y B = 4 / 2) and Q (2.5 / 0.5) on a known schedule;
    segment t0300 holds a duplicated 0d record, t0500 has no output.1d.nc, t1100 is a running segment (no SEG_OK)
    whose output.0d.nc is cut mid-file.
S3  subcritical, 0..9000 (0d and 1d every 1.0): c_1 fixed, c_2 = complex OU (tau = 10): |c_2|^2 has
    autocorrelation exp(-2 s / tau) (1/e time and tau_int = 5).
"""
import json
import os

import numpy as np
from netCDF4 import Dataset

NY, NX, KY_MAX = 128, 16, 8
KY = np.arange(KY_MAX + 1, dtype=float)
KX = 0.5 * np.arange(-4, 5)
KB, KP = 0.5, 0.8

S1 = dict(T=6000.0, seg=300.0, phi0=0.3, v=0.01, D=0.005, seed=11, b1=3.0, a2=0.2, b2=0.4, b3=1.0 / 3.0,
          rho=6.0, theta=0.1, donor_t=1500.0, window=[100.0, 6000.0])
S2 = dict(T=1000.0, seg=100.0, sched=[(0, 200, 4), (200, 350, 2), (350, 500, 4), (500, 800, 2), (800, 1001, 4)],
          dup_seg="t0300", dup_t=250.0, missing_1d="t0500")
S3 = dict(T=9000.0, seg=1000.0, tau=10.0, s=0.3, seed=5, window=[0.0, 9000.0])   # names stay t\d{4}


def toml(dt0, dt1, extra=""):
    return (f"[dimensions]\nnx = {NX}\nny = {NY}\nnz = 16\n\n[parameters]\nkb = {KB}\nkP = {KP}\n\n"
            f"[output.0d]\nsave_time = {dt0}\n\n[output.1d]\nsave_time = {dt1}\n{extra}")


def write_0d(path, t, en, sc, dt):
    with Dataset(path, "w") as ds:
        g = ds.createGroup("0")
        g.createDimension("time", None)
        g.createVariable("time", "f8", ("time",))[:] = t
        g.createVariable("dt", "f8", ("time",))[:] = dt
        for name, dd in (("energy", en), ("zp_scalars", sc)):
            s = g.createGroup(name)
            for k, v in dd.items():
                s.createVariable(k, "f8", ("time",))[:] = v


def write_1d(path, t, line_y, line_x):
    with Dataset(path, "w") as ds:
        g = ds.createGroup("0")
        g.createDimension("time", None)
        g.createVariable("time", "f8", ("time",))[:] = t
        g.createVariable("dt", "f8", ("time",))[:] = np.full(len(t), 0.01)
        s = g.createGroup("zp_profiles")
        s.createDimension("field", 4)
        s.createDimension("kx_line", len(KX))
        s.createDimension("ky_line", len(KY))
        s.createVariable("field", "i4", ("field",))[:] = np.arange(4)
        s.createVariable("kx_line", "f8", ("kx_line",))[:] = KX
        s.createVariable("ky_line", "f8", ("ky_line",))[:] = KY
        for nm, a, dim in (("line_y", line_y, "ky_line"), ("line_x", line_x, "kx_line")):
            s.createVariable(nm + "_real", "f8", ("time", "field", dim))[:] = a.real
            s.createVariable(nm + "_imag", "f8", ("time", "field", dim))[:] = a.imag


def lines_from_B(cB, rho=6.0, theta=0.1):
    """line_y (nt, 4, nky) from c_k(B) (nt, nky): Psi = i c_B / k, upar = rho e^{i theta} c_B, Phi = 0.01 c_B,
    dBpar = 0.02 c_B (k_y = 0 entries 0)."""
    L = np.zeros((cB.shape[0], 4, len(KY)), complex)
    k = KY.copy()
    k[0] = 1.0
    L[:, 1] = 1j * cB / k[None, :]
    L[:, 3] = rho * np.exp(1j * theta) * cB
    L[:, 0] = 0.01 * cB
    L[:, 2] = 0.02 * cB
    L[:, :, 0] = 0.0
    return L


def line_x_const(nt):
    """x-line: Phi(k_x = +-0.5) = 0.3 (Hermitian pair), everything else 0: E_xline = 1/2 x 2 x 0.25 x 0.09 = 0.0225."""
    Lx = np.zeros((nt, 4, len(KX)), complex)
    Lx[:, 0, np.isclose(np.abs(KX), 0.5)] = 0.3
    return Lx


def e_line_formula(cB, rho=6.0):
    """E_line of lines_from_B, written out: sum_k |c_k|^2 [k^2 1e-4 + 1 + c 4e-4 + rho^2], c = 1 + 1/kb."""
    c = 1 + 1 / KB
    a2 = np.abs(cB[:, 1:]) ** 2
    return (a2 * (KY[1:] ** 2 * 1e-4 + 1.0 + c * 4e-4 + rho ** 2)).sum(axis=1)


def c_aligned_S1():
    c = np.zeros(len(KY), complex)
    c[1] = -0.5j * S1["b1"]
    c[2] = 0.5 * (S1["a2"] - 1j * S1["b2"])
    c[3] = -0.5j * S1["b3"]
    return c


def phi_S1(t1):
    rng = np.random.default_rng(S1["seed"])
    w = np.concatenate([[0.0], np.cumsum(rng.standard_normal(len(t1) - 1) * np.sqrt(np.diff(t1)))])
    return S1["phi0"] + S1["v"] * t1 + np.sqrt(2 * S1["D"]) * w


def point(run_id, kind, window=None, ic=None):
    d = dict(run_id=run_id, kP=KP, kb=KB, tier="T1", nx=NX, ny=NY, nz=16, nu_perp=4e-11, nu_z=7.5e-14, seg=100.0,
             cadence="test")
    if kind == "subcrit":
        d.update(mode="subcrit", ic=ic or dict(type="kick", kick=dict(energy=1.0, energy_over_e_ref=1.0)),
                 outcome=dict(verdict="saturated", window=window))
    return d


def chain(run, t0d, t1d, en, sc, dt, Ly_, Lx_, seg, ok_until=None, skip_1d=(), dup=None):
    """split series into segments named by their end time (first segment includes t = 0)."""
    ends = np.arange(seg, t0d[-1] + 1e-9, seg)
    lo = -np.inf
    for e in ends:
        name = f"t{int(round(e)):04d}"
        d = os.path.join(run, name)
        os.makedirs(d, exist_ok=True)
        m0 = (t0d > lo + 1e-9) & (t0d <= e + 1e-9)
        m1 = (t1d > lo + 1e-9) & (t1d <= e + 1e-9)
        tt = t0d[m0].copy()
        ee = {k: v[m0] for k, v in en.items()}
        ss = {k: v[m0] for k, v in sc.items()}
        dd = dt[m0]
        if dup is not None and dup[0] == name:          # record at grid point within eps below, then again just after
            i = int(np.argmin(np.abs(tt - dup[1])))
            tt[i] = dup[1] - 1e-10
            ins = lambda a: np.insert(a, i + 1, a[i])
            tt = np.insert(tt, i + 1, dup[1] + 4e-4)
            ee = {k: ins(v) for k, v in ee.items()}
            ss = {k: ins(v) for k, v in ss.items()}
            dd = ins(dd)
        write_0d(os.path.join(d, "output.0d.nc"), tt, ee, ss, dd)
        if name not in skip_1d:
            write_1d(os.path.join(d, "output.1d.nc"), t1d[m1], Ly_[m1], Lx_[m1])
        dt0 = float(np.median(np.diff(t0d)))
        dt1 = float(np.median(np.diff(t1d)))
        open(os.path.join(d, "input.toml"), "w").write(toml(dt0, dt1))
        if ok_until is None or e <= ok_until + 1e-9:
            open(os.path.join(d, "SEG_OK"), "w").write(f"{t0d[m0][-1]!r} 2026-12-11T00:00:00+00:00\n")
        lo = e


def build(root):
    os.makedirs(root, exist_ok=True)
    # ---------------- S1
    run = os.path.join(root, "S1")
    os.makedirs(run, exist_ok=True)
    t0 = np.round(np.arange(0, S1["T"] + 1e-9, 0.1), 10)
    t1 = np.arange(0, S1["T"] + 1e-9, 1.0)
    phi = phi_S1(t1)
    ca = c_aligned_S1()
    cB = ca[None, :] * np.exp(1j * KY[None, :] * (0.5 * np.pi + phi[:, None]))
    Ly_ = lines_from_B(cB, S1["rho"], S1["theta"])
    el = float(e_line_formula(cB[:1], S1["rho"])[0])
    E0 = el + 20 + 2 * np.sin(t0 / 50)
    Q = 1 + 0.5 * np.sin(2 * np.pi * t0 / 7)
    en = dict(E=E0, Q_over_QMHD=Q, E_kx0=0.3 * E0)
    sc = dict(Q_es_over_QMHD=0.6 * Q, Q_em_over_QMHD=0.4 * Q, E_kx0_frac=np.full(len(t0), 0.3),
              E_ky0kz0_frac=np.full(len(t0), 0.1), dt_min=np.full(len(t0), 0.009))
    chain(run, t0, t1, en, sc, np.full(len(t0), 0.01), Ly_, line_x_const(len(t1)), S1["seg"])
    json.dump(point("S1", "subcrit", S1["window"], ic=dict(type="continuation", kick=None,
                    donor=dict(run_id="DONOR", t_state=S1["donor_t"]))), open(os.path.join(run, "point.json"), "w"))
    # ---------------- S2
    run = os.path.join(root, "S2")
    os.makedirs(run, exist_ok=True)
    t0 = np.round(np.arange(0, S2["T"] + 1e-9, 0.1), 10)
    t1 = np.arange(0, S2["T"] + 1e-9, 1.0)
    lev = lambda t: np.select([(t >= a - 1e-9) & (t < b - 1e-9) for a, b, _ in S2["sched"]], [l for _, _, l in S2["sched"]])
    c1 = np.zeros((len(t1), len(KY)), complex)
    c1[:, 1] = 0.5 * lev(t1)                      # B = L cos y: max_y B = L exactly (y = 0 on the grid), min = -L
    Ly_ = lines_from_B(c1)
    Q = np.where(lev(t0) == 4, 2.5, 0.5)
    E0 = 10.0 + e_line_formula(c1[np.minimum(np.round(t0).astype(int), len(t1) - 1)])
    en = dict(E=E0, Q_over_QMHD=Q, E_kx0=0.3 * E0)
    sc = dict(Q_es_over_QMHD=0.5 * Q, Q_em_over_QMHD=0.5 * Q, E_kx0_frac=np.full(len(t0), 0.3),
              E_ky0kz0_frac=np.full(len(t0), 0.1), dt_min=np.full(len(t0), 0.009))
    # running segment t1100: written in full, then cut mid-file, no SEG_OK
    t0r = np.round(np.arange(0, 1100 + 1e-9, 0.1), 10)
    t1r = np.arange(0, 1100 + 1e-9, 1.0)
    Qr = np.concatenate([Q, np.full(len(t0r) - len(t0), 0.5)])
    Er = np.concatenate([E0, np.full(len(t0r) - len(t0), E0[-1])])
    Lr = np.concatenate([Ly_, np.repeat(Ly_[-1:], len(t1r) - len(t1), axis=0)])
    chain(run, t0r, t1r, dict(E=Er, Q_over_QMHD=Qr, E_kx0=0.3 * Er),
          {k: np.concatenate([v, np.full(len(t0r) - len(t0), v[-1])]) for k, v in sc.items()},
          np.full(len(t0r), 0.01), Lr, line_x_const(len(t1r)), S2["seg"], ok_until=1000.0,
          skip_1d=(S2["missing_1d"],), dup=(S2["dup_seg"], S2["dup_t"]))
    p = os.path.join(run, "t1100", "output.0d.nc")
    b = open(p, "rb").read()
    open(p, "wb").write(b[: len(b) // 2])
    json.dump(point("S2", "prod4"), open(os.path.join(run, "point.json"), "w"))
    # ---------------- S3
    run = os.path.join(root, "S3")
    os.makedirs(run, exist_ok=True)
    t1 = np.arange(0, S3["T"] + 1e-9, 1.0)
    rng = np.random.default_rng(S3["seed"])
    a = np.exp(-1.0 / S3["tau"])
    xi = (rng.standard_normal(len(t1)) + 1j * rng.standard_normal(len(t1))) / np.sqrt(2)
    eta = np.zeros(len(t1), complex)
    eta[0] = S3["s"] * xi[0]
    for i in range(1, len(t1)):
        eta[i] = a * eta[i - 1] + np.sqrt(1 - a * a) * S3["s"] * xi[i]
    cB = np.zeros((len(t1), len(KY)), complex)
    cB[:, 1] = -1.5j
    cB[:, 2] = eta
    Ly_ = lines_from_B(cB)
    E0 = 10.0 + e_line_formula(cB)
    Q = np.ones(len(t1))
    en = dict(E=E0, Q_over_QMHD=Q, E_kx0=0.3 * E0)
    sc = dict(Q_es_over_QMHD=0.5 * Q, Q_em_over_QMHD=0.5 * Q, E_kx0_frac=np.full(len(t1), 0.3),
              E_ky0kz0_frac=np.full(len(t1), 0.1), dt_min=np.full(len(t1), 0.009))
    chain(run, t1, t1, en, sc, np.full(len(t1), 0.01), Ly_, line_x_const(len(t1)), S3["seg"])
    json.dump(point("S3", "subcrit", S3["window"]), open(os.path.join(run, "point.json"), "w"))
    return root
