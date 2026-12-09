#!/usr/bin/env python3
"""
Subcritical tooling, test 1: init method "kick" (48x24x48, test cadence, tfinal 0.2; inputs from campaign.segment_toml).
Cases: a plain kick E = 2 (default partition, band k_perp <= 3, |k_z| <= 2); b kick+streamer (E = 2, A = 1.2, R = 9);
c plain kick E = 0.7, partition [0.1, 0.2, 0.3, 0.4], k_perp <= 2, |k_z| <= 1, other seed.
Checks on the captured t = 0 fields (fields_t0.npz) and on the t = 0 diagnostic records:
  per-field box energies = partition x E (numpy and energy diagnostic, rel. 1e-12); band confinement (no stored
  amplitude outside the band except the streamer line); equal energy per mode (k_perp |Phi|, k_perp |Psi|, |dBpar|,
  |upar| constant in the band); k_y = 0 plane Hermitian; mean line k_x = k_z = 0 zero (a, c); streamer (b):
  mean_profiles at t = 0: max_y dBx = A and upar = R dBx (ratio and phase) to 1e-12.
Copy: flucs/zpinch_tools/subcrit/.   Usage: python subcrit_t1_kick.py WORKDIR
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subcrit_common as sc  # noqa: E402

work = os.path.abspath(sys.argv[1])
R = sc.Report("test 1 (kick IC)")
A, RR = 1.2, 9.0
cases = {
    "a_plain": dict(energy=2.0, kperp_max=3.0, kz_max=2.0, partition=[0.25] * 4, seed=11, streamer_amp=0.0,
                    streamer_upar_ratio=0.0),
    "b_streamer": dict(energy=2.0, kperp_max=3.0, kz_max=2.0, partition=[0.25] * 4, seed=11, streamer_amp=A,
                       streamer_upar_ratio=RR),
    "c_partition": dict(energy=0.7, kperp_max=2.0, kz_max=1.0, partition=[0.1, 0.2, 0.3, 0.4], seed=5,
                        streamer_amp=0.0, streamer_upar_ratio=0.0),
}
for name, k in cases.items():
    d = os.path.join(work, name)
    typ = "kick+streamer" if k["streamer_amp"] else "kick"
    sc.write_input(d, sc.tiny_cfg(run_id=name, ic=dict(type=typ, kick=k, donor=None, scale_fields=[1.0] * 4)), 0.2)
    rc = sc.run(d)
    R.check(f"{name}: FLUCS exit 0", rc == 0, f"rc {rc}")
    if rc:
        continue
    z = sc.load_t0(d)
    F, kx, ky, kz, mask, c = z["F"], z["kx"], z["ky"], z["kz"], z["mask"], float(z["c"])
    kperp = np.sqrt(kx ** 2 + ky ** 2)
    tol = 1e-9
    band = mask & (kperp > tol) & (kperp <= k["kperp_max"] + tol) & (np.abs(kz) <= k["kz_max"] + tol) & \
        ~((np.abs(kx) < tol) & (np.abs(kz) < tol))
    line = (np.abs(kx) < tol) & (np.abs(kz) < tol)
    Fk = np.where(band[None], F, 0)          # kick part (the streamer lives on the excluded line)
    target = np.array(k["partition"]) * k["energy"]
    ep = sc.energy_parts(Fk, kx, ky, mask, c)
    rel = np.max(np.abs(ep - target) / target)
    R.check(f"{name}: numpy E parts = partition x E", rel < 1e-12, f"max rel err {rel:.2e}; parts {np.round(ep, 6)}")
    # outside the band
    outside = np.abs(F[:, ~band & ~line]).max()
    R.check(f"{name}: no amplitude outside the band", outside == 0.0, f"max |X| outside {outside:.1e}; "
            f"{int(band.sum())} band modes/field (stored half grid)")
    # equal energy per mode
    mag = np.abs(F[:, band]) * np.stack([kperp[band], kperp[band], np.ones(band.sum()), np.ones(band.sum())])
    spread = np.max(mag.max(axis=1) / mag.min(axis=1) - 1)
    R.check(f"{name}: equal energy per mode (k_perp|Phi|, k_perp|Psi|, |dBpar|, |upar| const.)", spread < 1e-12,
            f"max/min - 1 = {spread:.1e}")
    # Hermitian k_y = 0 plane
    nz, nx = F.shape[1], F.shape[2]
    ciz, cix = (-np.arange(nz)) % nz, (-np.arange(nx)) % nx
    P = F[:, :, :, 0]
    herm = np.abs(P - np.conj(P[:, ciz[:, None], cix[None, :]])).max() / np.abs(F).max()
    R.check(f"{name}: k_y = 0 plane Hermitian", herm < 1e-15, f"max |X(-k) - X(k)*| / max|X| = {herm:.1e}")
    # diagnostic t = 0 record
    t0, dg = sc.diag_first(d, ["E_uperp", "E_bperp", "E_dbpar", "E_upar", "E"])
    full = sc.energy_parts(F, kx, ky, mask, c)
    dv = np.array([dg[n] for n in ("E_uperp", "E_bperp", "E_dbpar", "E_upar")])
    reld = np.max(np.abs(dv - full) / full)
    R.check(f"{name}: energy diagnostic at t = {t0:g} = numpy parts", t0 == 0.0 and reld < 1e-12,
            f"max rel err {reld:.2e}")
    if not k["streamer_amp"]:
        reld2 = np.max(np.abs(dv - target) / target)
        R.check(f"{name}: energy diagnostic = partition x E", reld2 < 1e-12, f"max rel err {reld2:.2e}")
        ml = np.abs(F[:, line]).max()
        R.check(f"{name}: mean line k_x = k_z = 0 zero", ml == 0.0, f"max |X| on the line {ml:.1e}")
    else:
        sys.path.insert(0, sc.SRC)
        from flucs.systems.zpinch_fourier.zpinch_readers import mean_profiles
        mp = mean_profiles([os.path.join(d, "output.1d.nc")], nx=48, ny=24)
        i0 = int(np.argmin(np.abs(mp["t"])))
        dbx, up = mp["dBx_y"][i0], mp["upar_y"][i0]
        e1 = abs(dbx.max() - A) / A
        e2 = np.abs(up - RR * dbx).max() / (RR * A)
        y = mp["y"]
        e3 = np.abs(dbx - A * np.sin(y)).max() / A
        R.check(f"{name}: mean_profiles t = {mp['t'][i0]:g}: max_y dBx = A", e1 < 1e-12, f"max_y dBx {dbx.max():.15f}, "
                f"rel err {e1:.1e}; |dBx - A sin y| / A = {e3:.1e}")
        R.check(f"{name}: upar = R dBx (ratio and phase)", e2 < 1e-12, f"max |upar - R dBx| / (R A) = {e2:.1e}")
        es = full - sc.energy_parts(Fk, kx, ky, mask, c)
        want = np.array([0.0, A ** 2 / 4, 0.0, (RR * A / 2) ** 2])
        R.check(f"{name}: streamer line energy (0, A^2/4, 0, (RA/2)^2)", np.abs(es - want).max() < 1e-12 * want.max(),
                f"{np.round(es, 12)}")
    R.info(f"{name}: run.log: {sc.log_has(d, 'Kick: band[^;]*')}")
sys.exit(R.done(os.path.join(work, "result.txt")))
