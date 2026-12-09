#!/usr/bin/env python3
"""
Subcritical tooling, test 2: [restart] scale_fields and restarts with changed parameters / grid (48x24x48 tiny runs;
inputs from campaign.segment_toml with an "ic" donor entry, i.e. restart_from = "../donor_state.nc", reset_time).
  A  kick (kP 0.8, kb 1.6, E = 1), tfinal 2 -> restart.nc, copied to WORKDIR/donor_state.nc
  B  restart from it with scale_fields [2, 0.5, 3, -1]: t = 0 fields = s x A's state exactly; first energy record
     = s^2 x A's parts (rel 1e-12); run.log reports the scaling; time reset to 0
  C  restart with kP 0.4, kb 0.8 (scale 1): fields = A's exactly; run.log shows the new kb, kP; E_dbpar ratio = c_C/c_A
  D  restart onto 36x24x36 (mode copy, the T2 -> T1 situation in miniature): common modes equal, energy lost reported
Copy: flucs/zpinch_tools/subcrit/.   Usage: python subcrit_t2_restart.py WORKDIR
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subcrit_common as sc  # noqa: E402

work = os.path.abspath(sys.argv[1])
R = sc.Report("test 2 (restart scaling)")
kick = dict(energy=1.0, kperp_max=3.0, kz_max=2.0, partition=[0.25] * 4, seed=3, streamer_amp=0.0,
            streamer_upar_ratio=0.0)
dA = os.path.join(work, "A")
sc.write_input(dA, sc.tiny_cfg(run_id="A", kP=0.8, kb=1.6, ic=dict(type="kick", kick=kick, donor=None,
                                                                   scale_fields=[1.0] * 4)), 2.0)
rc = sc.run(dA)
R.check("A: FLUCS exit 0", rc == 0, f"rc {rc}")
shutil.copyfile(os.path.join(dA, "restart.nc"), os.path.join(work, "donor_state.nc"))
FA, tA = sc.state_fields(os.path.join(work, "donor_state.nc"))
z = sc.load_t0(dA)
kx, ky, kz, mask = z["kx"], z["ky"], z["kz"], z["mask"]
cA = 1 + 1 / 1.6
eA = sc.energy_parts(FA, kx, ky, mask, cA)
R.info(f"A: state t = {tA:.4f}, E parts {np.round(eA, 6)}")


def donor_ic(scale):
    return dict(type="scaled" if any(x != 1 for x in scale) else "continuation", kick=None,
                donor=dict(run_id="A", state="donor_state.nc"), scale_fields=scale)


s = np.array([2.0, 0.5, 3.0, -1.0])
dB = os.path.join(work, "B")
txt = sc.write_input(dB, sc.tiny_cfg(run_id="B", kP=0.8, kb=1.6, ic=donor_ic(s.tolist())), 0.2)
R.check("B: input has restart_from donor, reset_time, scale_fields",
        all(x in txt for x in ('restart_from = "../donor_state.nc"', "reset_time = true",
                               "scale_fields = [2.0, 0.5, 3.0, -1.0]")))
rc = sc.run(dB)
R.check("B: FLUCS exit 0", rc == 0, f"rc {rc}")
FB = sc.load_t0(dB)["F"]
err = np.abs(FB - s[:, None, None, None] * FA).max()
R.check("B: t = 0 fields = scale x donor fields (exact)", err == 0.0, f"max |diff| {err:.1e}")
t0, dg = sc.diag_first(dB, ["E_uperp", "E_bperp", "E_dbpar", "E_upar"])
dv = np.array([dg[n] for n in ("E_uperp", "E_bperp", "E_dbpar", "E_upar")])
rel = np.max(np.abs(dv - s ** 2 * eA) / (s ** 2 * eA))
R.check(f"B: first energy record (t = {t0:g}) = s^2 x donor parts", rel < 1e-12 and t0 == 0.0,
        f"max rel err {rel:.2e}")
R.check("B: run.log reports scale_fields", bool(sc.log_has(dB, r"Restart scale_fields = \[2\.0, 0\.5, 3\.0, -1\.0\]")),
        str(sc.log_has(dB, r"Restart scale_fields[^\n]*"))[:160])

dC = os.path.join(work, "C")
sc.write_input(dC, sc.tiny_cfg(run_id="C", kP=0.4, kb=0.8, ic=donor_ic([1.0] * 4)), 0.2)
rc = sc.run(dC)
R.check("C: FLUCS exit 0", rc == 0, f"rc {rc}")
FC = sc.load_t0(dC)["F"]
R.check("C: t = 0 fields = donor fields (exact)", np.abs(FC - FA).max() == 0.0)
R.check("C: run.log shows the new parameters", bool(sc.log_has(dC, r"kb = 0\.8, kP = 0\.4")),
        str(sc.log_has(dC, r"Z-pinch: kb[^\n]*")))
t0, dg = sc.diag_first(dC, ["E_dbpar", "E_uperp"])
cC = 1 + 1 / 0.8
r1 = dg["E_dbpar"] / eA[2] / (cC / cA) - 1
r2 = dg["E_uperp"] / eA[0] - 1
R.check("C: E_dbpar ratio = c_C / c_A, E_uperp unchanged", abs(r1) < 1e-12 and abs(r2) < 1e-12,
        f"rel errs {r1:.1e}, {r2:.1e}")

dD = os.path.join(work, "D")
sc.write_input(dD, sc.tiny_cfg(run_id="D", kP=0.8, kb=1.6, nx=36, nz=36, ic=donor_ic([1.0] * 4)), 0.2)
rc = sc.run(dD)
R.check("D: FLUCS exit 0 (36x24x36 from the 48x24x48 donor)", rc == 0, f"rc {rc}")
zD = sc.load_t0(dD)
eD = sc.energy_parts(zD["F"], zD["kx"], zD["ky"], zD["mask"], cA)
# common modes: compare by wavenumber
key = lambda kzv, kxv, kyv: np.round(np.stack([kzv, kxv, kyv], -1) * 4).astype(int)  # noqa: E731
kD = key(zD["kz"], zD["kx"], zD["ky"])[zD["mask"]]
kA = {tuple(v): i for i, v in enumerate(key(kz, kx, ky)[mask])}
FAm, FDm = FA[:, mask], zD["F"][:, zD["mask"]]
idx = np.array([kA[tuple(v)] for v in kD])
R.check("D: modes of the smaller grid = donor modes (exact)", np.abs(FDm - FAm[:, idx]).max() == 0.0,
        f"{len(idx)} of {FAm.shape[1]} solved modes kept")
logD = str(sc.log_has(dD, r"Restart state: E parts[^\n]*"))[:120]
R.info(f"D: energy kept {eD.sum():.6f} of {eA.sum():.6f} ({100 * (1 - eD.sum() / eA.sum()):.3f} % lost); "
       f"run.log: {logD}")
sys.exit(R.done(os.path.join(work, "result.txt")))
