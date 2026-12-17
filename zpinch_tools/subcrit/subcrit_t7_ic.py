#!/usr/bin/env python3
"""
Subcritical tooling, test 7 (CPU, login node): initial conditions of the T1 / T2 comparison (task pilot_fixes_and_round2
1.5, 2026-12-18). The methods of the real ZPinchFourier class (_init_kick, _box_energy_parts, prepare_restart_data) are run
on a bare instance with numpy arrays: no GPU is needed, and nothing here replaces the code under test.

A  padded kick ([init] kick_nz): the nz = 512 field with kick_nz = 256 against the nz = 256 field, seed 257, E = E_ref, kb 0.2
   (the pilot's kick E1): T1 modes bit-identical, every other mode zero, same energy by field and same Q(0); Hermitian
   k_y = 0 plane; without kick_nz the T2 field is another realisation (the pilot pair; control); refused: kick_nz > nz,
   kick_nz too small for kz_max. The same on a tiny grid (48 -> 72, not a power of two) with a streamer seed.
B  unchanged default: the T1 and T2 fields without kick_nz are bit-identical to those of the committed code before this change
   (git show BASE:...), and their energies and Q(0) equal the t = 0 records of the pilot runs K-P04B05-E1-T1 / -T2 (made on the
   GPU; input.toml of the pilot read back).
C  tier change: the final T1 state of K-P04B05-E1-T1 (t = 1e4) on the T2 grid through prepare_restart_data: T1 modes
   bit-identical, every other mode zero, energy by field equal and equal to the run's last energy record. The donor is only read.
D  campaign.py make: --kick-nz 256 writes kick_nz = 256 (and nothing without it); a T2 continuation of a T1 donor: donor copy
   = donor state, restart_from / reset_time, grid note; cap in point.json; --dry-run writes nothing.
Copy: flucs/zpinch_tools/subcrit/.   Usage: python subcrit_t7_ic.py WORK [BASE]   (WORK must not exist; BASE default pilot-1e4)
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subcrit_common as sc  # noqa: E402

sys.path.insert(0, sc.SRC)
REPO = os.path.expanduser("~/flucs_work/flucs")
PILOT = os.path.expanduser("~/flucs_work/runs/subcrit_pilot")
ZPF = "src/flucs/systems/zpinch_fourier/zpinch_fourier.py"
KICK = dict(kperp_max=3.0, kz_max=2.0, energy=238.4293, partition=[0.25] * 4, rand_seed=257, streamer_amp=0.0,
            streamer_upar_ratio=0.0)


def base_class(rev):
    """ZPinchFourier of git revision rev (its module compiled from `git show`, imports from the working tree)."""
    import flucs.systems.zpinch_fourier.zpinch_fourier as now
    txt = subprocess.run(["git", "-C", REPO, "show", f"{rev}:{ZPF}"], capture_output=True, text=True, check=True).stdout
    m = types.ModuleType("flucs.systems.zpinch_fourier.zpinch_fourier_base")
    m.__package__, m.__file__ = now.__package__, now.__file__
    exec(compile(txt, f"{rev}:{ZPF}", "exec"), m.__dict__)
    return m.ZPinchFourier


def system(cls, nx, ny, nz, kb, inp):
    """a bare instance with what the methods under test read (box 4 pi x 2 pi x 2 pi; 2/3 rule, k_perp = 0 unsolved)."""
    o = object.__new__(cls)
    o.nx, o.ny, o.nz, o.half_ny = nx, ny, nz, ny // 2 + 1
    o.Lx, o.Ly, o.Lz = 4 * np.pi, 2 * np.pi, 2 * np.pi
    o.kx, o.kz = 0.5 * nx * np.fft.fftfreq(nx), nz * np.fft.fftfreq(nz)
    o.ky = np.arange(o.half_ny, dtype=float)
    o.half_tuple, o.number_of_fields = (nz, nx, o.half_ny), 4
    o.float, o.complex, o.c_dbpar = np.float64, np.complex128, 1.0 + 1.0 / kb
    kz, kx, ky = np.meshgrid(o.kz, o.kx, o.ky, indexing="ij")
    o.solved_grid_mask = ((3 * np.abs(kz) < nz) & (3 * np.abs(2 * kx) < nx) & (3 * ky < ny)
                          & ~((kx == 0) & (ky == 0))).astype(float)
    o.input = {**{f"init.{k}": v for k, v in inp.items()}, "dimensions.Lx": o.Lx, "dimensions.Ly": o.Ly,
               "dimensions.Lz": o.Lz}
    o.input.setdefault("init.kick_nz", 0)
    return o


def quiet(f):
    with contextlib.redirect_stdout(io.StringIO()):
        return f()


def kick(cls, grid, kb, **over):
    o = system(cls, *grid, kb, dict(KICK, **over))
    quiet(o._init_kick)
    return o, np.asarray(o.fields_initial)


def numbers(o, F, kb, kP=0.8):
    """(E parts, Q/Q_MHD): independent numpy sums in mode order (subcrit_common.energy_parts; Qhat = -(1 + kb) <dBpar u_x> +
    kb <upar dB_x>, u_x = -d_y Phi, dB_x = -d_y Psi, SPEC.md)."""
    kz, kx, ky = (np.broadcast_to(k, o.half_tuple) for k in o.get_broadcast_wavenumbers())
    m = o.solved_grid_mask.astype(bool)
    w = np.where(ky > 0, 2.0, 1.0) * m
    ux, bx = -1j * ky * F[0], -1j * ky * F[1]
    q = np.sum(w * (-(1 + kb) * (F[2] * ux.conj()).real + kb * (F[3] * bx.conj()).real))
    return sc.energy_parts(F, kx, ky, m, 1 + 1 / kb), q / (2 * np.pi) ** 2 / (2 * kb * kP) ** 1.5


def split(F, nz1):
    """(the modes of the nz1 grid in its FFT order, max |.| of all other modes)."""
    nz = F.shape[1]
    r = np.arange(nz1)
    r[(nz1 + 1) // 2:] += nz - nz1
    rest = np.ones(nz, bool)
    rest[r] = False
    return F[:, r], float(np.abs(F[:, rest]).max())


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - b) / np.abs(b)))


def part_a(R, Z):
    T1, T2 = (256, 128, 256), (256, 128, 512)
    o1, F1 = kick(Z, T1, 0.2)
    o2, F2 = kick(Z, T2, 0.2, kick_nz=256)
    S, rest = split(F2, 256)
    R.check("A padded T2 kick restricted to the T1 modes = T1 kick (bit for bit)", np.array_equal(S, F1),
            f"max |diff| {np.abs(S - F1).max():.1e}")
    R.check("A every other T2 mode is zero", rest == 0.0, f"max {rest:.1e}")
    (e1, q1), (e2, q2) = numbers(o1, F1, 0.2), numbers(o2, F2, 0.2)
    R.check("A same energy by field and same Q(0)", rel(e2, e1) < 1e-14 and abs(q2 - q1) < 1e-14 * max(1, abs(q1)),
            f"E {e1.sum():.10f} / {e2.sum():.10f}; Q/Q_MHD(0) {q1:.12e} / {q2:.12e}")
    P = F2[:, :, :, 0]
    i, j = (-np.arange(512)) % 512, (-np.arange(256)) % 256
    h = np.abs(P - np.conj(P[:, i[:, None], j[None]])).max()
    R.check("A k_y = 0 plane of the padded field exactly Hermitian", h == 0.0, f"{h:.1e}")
    _, F3 = kick(Z, T2, 0.2)
    S3, _ = split(F3, 256)
    q3 = numbers(o2, F3, 0.2)[1]
    R.check("A control: the T2 kick without kick_nz is another realisation", np.abs(S3 - F1).max() > 0.1 * np.abs(F1).max(),
            f"Q(0) {q3:.4f} against {q1:.4f}")
    for bad, why in ((768, "> nz"), (6, "too small for kz_max 2"), (-4, "negative")):
        try:
            kick(Z, T2, 0.2, kick_nz=bad)
            ok = False
        except Exception as e:          # noqa: BLE001
            ok = "kick_nz" in str(e)
        R.check(f"A kick_nz = {bad} ({why}) refused", ok)
    kw = dict(streamer_amp=1.2, streamer_upar_ratio=9.0, energy=2.0)
    _, G1 = kick(Z, (48, 24, 48), 0.2, **kw)
    _, G2 = kick(Z, (48, 24, 72), 0.2, kick_nz=48, **kw)
    S, rest = split(G2, 48)
    R.check("A tiny 48 -> 72 with a streamer seed: the same", np.array_equal(S, G1) and rest == 0.0)
    return F1, F3


def first_record(run):
    from flucs.systems.zpinch_fourier.zpinch_readers import load_diag
    n = ["E_uperp", "E_bperp", "E_dbpar", "E_upar", "Q_over_QMHD"]
    t, d = load_diag([os.path.join(run, "t0100", "output.0d.nc")], "energy", n)
    i = int(np.argmin(t))
    return float(t[i]), [float(d[k][i]) for k in n]


def part_b(R, Z, base, F1, F3):
    B = base_class(base)
    for tier, nz, F in (("T1", 256, F1), ("T2", 512, F3)):
        o, G = kick(B, (256, 128, nz), 0.2)
        R.check(f"B {tier} kick without kick_nz = the code of {base} (bit for bit)", np.array_equal(F, G))
        run = os.path.join(PILOT, f"K-P04B05-E1-{tier}")
        k = json.load(open(os.path.join(run, "point.json")))["ic"]["kick"]
        same = k["energy"] == KICK["energy"] and k["seed"] == 257 and (k["kperp_max"], k["kz_max"]) == (3.0, 2.0)
        t, rec = first_record(run)
        e, q = numbers(o, F, 0.2)
        R.check(f"B {tier}: E parts and Q(0) = the t = 0 record of {os.path.basename(run)} (GPU)", same and t == 0.0 and
                rel(e, np.array(rec[:4])) < 1e-12 and abs(q - rec[4]) < 1e-10 * abs(q), f"Q(0) {q:.10e} / {rec[4]:.10e}")


def part_c(R, Z):
    from netCDF4 import Dataset
    from flucs.systems.zpinch_fourier.zpinch_readers import load_diag
    run = os.path.join(PILOT, "K-P04B05-E1-T1")
    path, t = sc.campaign().final_state(run)
    st0 = (os.path.getsize(path), os.path.getmtime(path))
    F1, ts = sc.state_fields(path)
    with Dataset(path) as ds:
        inp = np.asarray(ds["input_file"][...])
    o1 = system(Z, 256, 128, 256, 0.2, KICK)
    o2 = system(Z, 256, 128, 512, 0.2, KICK)
    o2.restart_manager = types.SimpleNamespace(data=dict(fields=dict(data=F1), input_file=dict(data=inp)))
    F2 = quiet(o2.prepare_restart_data)
    S, rest = split(F2, 256)
    R.check(f"C T1 state ({path[len(PILOT) + 1:]}, t = {ts:.3f}) on the T2 grid: T1 modes bit-identical, others zero",
            F2.shape == (4, 512, 256, 65) and np.array_equal(S, F1) and rest == 0.0)
    (e1, q1), (e2, q2) = numbers(o1, F1, 0.2), numbers(o2, F2, 0.2)
    R.check("C energy by field and Q preserved", rel(e2, e1) < 1e-13 and abs(q2 - q1) < 1e-13, f"E {e1.sum():.10f} / "
            f"{e2.sum():.10f}; Q/Q_MHD {q1:.8f} / {q2:.8f}")
    tt, d = load_diag([os.path.join(os.path.dirname(path), "output.0d.nc")], "energy", ["E"])
    o = np.argsort(tt)[-2:]                      # the state is up to one record (0.1) later than the last energy record
    E = float(np.polyval(np.polyfit(tt[o] - ts, d["E"][o], 1), 0.0))
    R.check("C energy = the run's energy record", abs(e2.sum() / E - 1) < 1e-4, f"{e2.sum():.6f} / {E:.6f} (last two records, "
            f"to {np.max(tt):.4f}, extrapolated to the state at {ts:.4f})")
    R.check("C donor state untouched", st0 == (os.path.getsize(path), os.path.getmtime(path)))


def part_d(R, work):
    def camp(*a):
        p = subprocess.run([sc.VENV_PY, "-W", "ignore", sc.CAMPAIGN, *a], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    kk = ["--kP", "0.8", "--kb", "0.2", "--mode", "subcrit", "--ic", "kick", "--kick-energy", "238.4293", "--auto-extend",
          "--t-end", "300", "--cap", "300"]
    for rid, tier, extra in (("KT1", "T1", []), ("KT2", "T2", ["--kick-nz", "256"])):
        run = os.path.join(work, rid)
        rc, out = camp("make", run, "--tier", tier, *kk, *extra, "--dry-run")
        R.check(f"D make --dry-run {rid}: rc 0, nothing written", rc == 0 and "DRY RUN" in out and not os.path.exists(run),
                out.strip()[-200:] if rc else "")
        rc, out = camp("make", run, "--tier", tier, *kk, *extra)
        txt = open(os.path.join(run, "t0100", "input.toml")).read() if rc == 0 else ""
        p = json.load(open(os.path.join(run, "point.json"))) if rc == 0 else {}
        R.check(f"D make {rid}: kick_nz {'= 256' if extra else 'absent'}, cap 300 in point.json, decay rules frozen",
                rc == 0 and ("\nkick_nz = 256" in txt) == bool(extra) and p["subcrit"]["cap"] == p["subcrit"]["params"]["cap"]
                == 300.0 and p["subcrit"]["decay"] == json.loads(json.dumps(sc.campaign().DECAY_RULES)),
                out.strip()[-200:] if rc else "")
    rc, out = camp("make", os.path.join(work, "bad"), "--tier", "T1", *kk, "--kick-nz", "512")
    R.check("D make --kick-nz 512 on T1 refused", rc != 0 and "kick-nz" in out and not os.path.exists(os.path.join(work, "bad")))
    don = os.path.join(PILOT, "K-P04B05-E1-T1")
    run = os.path.join(work, "CT2")
    rc, out = camp("make", run, "--tier", "T2", "--kP", "0.8", "--kb", "0.2", "--mode", "subcrit", "--ic", "continuation",
                   "--donor", don, "--auto-extend", "--t-end", "300", "--cap", "300")
    txt = open(os.path.join(run, "t0100", "input.toml")).read() if rc == 0 else ""
    md = [hashlib.md5(open(f, "rb").read()).hexdigest() for f in (os.path.join(run, "donor_state.nc"),
                                                                  sc.campaign().final_state(don)[0])] if rc == 0 else [0, 1]
    R.check("D T2 continuation of the T1 donor: copy = donor's t10000 state, restart_from, reset_time, nz 512", rc == 0 and
            md[0] == md[1] and 'restart_from = "../donor_state.nc"' in txt and "reset_time = true" in txt and "nz = 512" in txt
            and "t10000/state.nc" in out and "donor FINAL" in out, out.strip()[-300:] if rc else "")


def main():
    work, base = os.path.abspath(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "pilot-1e4"
    if os.path.exists(work):
        raise SystemExit(f"{work} exists")
    os.makedirs(work)
    R = sc.Report("test 7 (T1 / T2 initial conditions)")
    from flucs.systems.zpinch_fourier.zpinch_fourier import ZPinchFourier as Z
    F1, F3 = part_a(R, Z)
    part_b(R, Z, base, F1, F3)
    part_c(R, Z)
    part_d(R, work)
    return R.done()


if __name__ == "__main__":
    sys.exit(main())
