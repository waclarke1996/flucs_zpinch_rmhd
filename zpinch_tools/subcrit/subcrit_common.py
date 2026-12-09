#!/usr/bin/env python3
"""
Helpers for the subcritical-tooling GPU tests (runs/review/subcrit_t*.py; copies in flucs/zpinch_tools/subcrit/).

    python subcrit_common.py run FOLDER   run FLUCS on FOLDER/input.toml in this process, with the t = 0 fields
                                          (after FourierSystem.setup_initial_conditions: init method or restart +
                                          scale_fields, unsolved modes zeroed, reality check) saved to
                                          FOLDER/fields_t0.npz (F, kz, kx, ky, mask, c, Ly); stdout -> run.log

Inputs are written with campaign.segment_toml (the exact text the campaign tooling produces).
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.expanduser("~/flucs_work/.venv/bin/python")
CAMPAIGN = os.environ.get("CAMPAIGN_PY", os.path.expanduser("~/flucs_work/flucs/zpinch_tools/stage4a/campaign.py"))
SRC = os.path.expanduser("~/flucs_work/flucs/src")


def campaign():
    import importlib.util
    spec = importlib.util.spec_from_file_location("campaign", CAMPAIGN)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tiny_cfg(**kw):
    """campaign cfg for a 48x24x48 test-cadence run (D1a tiny-chain dissipation)."""
    cfg = dict(run_id="test", kP=0.8, kb=0.2, tier="T1", nx=48, ny=24, nz=48, nu_perp=2e-6, nu_z=1e-8, seg=10.0,
               cadence="test", amplitude=1e-5, seed=257)
    cfg.update(kw)
    return cfg


def write_input(folder, cfg, tfinal):
    os.makedirs(folder, exist_ok=True)
    txt = campaign().segment_toml(cfg, float(tfinal), None)
    with open(os.path.join(folder, "input.toml"), "w") as fh:
        fh.write(txt)
    return txt


def run(folder):
    """FLUCS in a subprocess with the capture patch; returns the exit code."""
    with open(os.path.join(folder, "run.log"), "w") as fh:
        return subprocess.run([VENV_PY, os.path.abspath(__file__), "run", os.path.abspath(folder)], stdout=fh,
                              stderr=subprocess.STDOUT).returncode


def _run_here(folder):
    import pathlib
    sys.path.insert(0, SRC)
    from flucs.solvers.fourier.fourier_system import FourierSystem
    orig = FourierSystem.setup_initial_conditions

    def patched(self):
        orig(self)
        kz, kx, ky = (np.broadcast_to(k, self.half_tuple) for k in self.get_broadcast_wavenumbers())
        np.savez(os.path.join(folder, "fields_t0.npz"), F=np.asarray(self.fields_initial), kz=kz, kx=kx, ky=ky,
                 mask=self.get_solved_grid_mask().astype(bool), c=float(self.c_dbpar), Ly=float(self.Ly))

    FourierSystem.setup_initial_conditions = patched
    os.chdir(folder)
    from flucs.flucs import run_flucs
    run_flucs(pathlib.Path("input.toml").resolve())


def load_t0(folder):
    return dict(np.load(os.path.join(folder, "fields_t0.npz")))


def energy_parts(F, kx, ky, mask, c):
    """(E_uperp, E_bperp, E_dbpar, E_upar), box average, w = 2 for ky > 0 (independent numpy version)."""
    w = np.where(ky > 0, 2.0, 1.0) * mask
    k2 = kx ** 2 + ky ** 2
    a2 = np.abs(F) ** 2
    return np.array([0.5 * np.sum(w * k2 * a2[0]), 0.5 * np.sum(w * k2 * a2[1]), 0.5 * np.sum(w * c * a2[2]),
                     0.5 * np.sum(w * a2[3])])


def state_fields(path):
    from netCDF4 import Dataset
    with Dataset(path) as ds:
        return (np.asarray(ds["fields_real"][:]) + 1j * np.asarray(ds["fields_imag"][:]),
                float(ds["current_time"][...]))


def diag_first(folder, names, out="output.0d.nc", diag="energy"):
    """(t, {name: value}) of the first record of a diagnostic."""
    sys.path.insert(0, SRC)
    from flucs.systems.zpinch_fourier.zpinch_readers import load_diag
    t, d = load_diag([os.path.join(folder, out)], diag, names)
    o = np.argsort(t, kind="stable")
    return float(t[o][0]), {k: np.asarray(d[k])[o][0] for k in names}


def log_has(folder, pattern):
    txt = open(os.path.join(folder, "run.log"), encoding="utf-8", errors="replace").read()   # node locale may be ASCII
    m = re.search(pattern, txt)
    return m.group(0) if m else None


class Report:
    def __init__(self, title):
        self.title, self.nfail, self.lines = title, 0, []
        self.info(f"flucs HEAD {os.environ.get('FLUCS_HEAD', '?')} ({os.environ.get('FLUCS_TREE', 'tree not checked')}); "
                  f"campaign.py {CAMPAIGN}")

    def check(self, name, ok, detail=""):
        self.nfail += not ok
        line = f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else "")
        print(line, flush=True)
        self.lines.append(line)

    def info(self, text):
        print(f"INFO {text}", flush=True)
        self.lines.append(f"INFO {text}")

    def done(self, path=None):
        print(f"{self.title}: {self.nfail} FAIL", flush=True)
        if path:
            with open(path, "w") as fh:
                fh.write("\n".join(self.lines + [f"{self.title}: {self.nfail} FAIL"]) + "\n")
        return 1 if self.nfail else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        _run_here(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)
