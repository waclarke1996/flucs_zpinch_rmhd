#!/usr/bin/env python3
"""
Stage 4a STEP 5: production-scan campaign tooling (DRY RUN: writes CSV / plan files only, submits nothing).

    python campaign.py points                -> campaign_points.csv (+ printed summary)
    python campaign.py plan [--speed FILE]   -> campaign_plan.txt (job list, GPU-h per GPU type, wall days, disk)
    python campaign.py make RUN --point ID [--t-end auto|T]      -> new chain folder RUN (run.sh, point.json, tEEEE/)
    python campaign.py make RUN --kP X --kb Y --tier T1 [--grid nx,ny,nz --nu-perp A --nu-z B --cadence test ...]
    python campaign.py extend RUN --t-end T                     -> append segments up to T (refuses after EARLY_STOP)
    python campaign.py assess RUN                               -> extension-rule verdict for a finished chain
Subcritical campaign (zpinch_docs/RUNNING_FLUCS.md "Subcritical tooling"; prod4 behaviour unchanged):
    python campaign.py make RUN --kP X --kb Y --tier T1 --mode subcrit --ic kick --kick-energy E [--streamer A,R ...]
    python campaign.py make RUN ... --mode subcrit --ic continuation|scaled --donor DONOR_RUN [--scale s1,s2,s3,s4]
                                     [--auto-extend --enqueue]  (todo entry in RUN's parent ROOT/queue)
                                     [--cap C] [--kick-nz N] [--dry-run]  (--cap: end of the automatic extensions)
    python campaign.py check-decay RUN                          -> rc 20 + EARLY_STOP if decayed / decaying
    python campaign.py line-make ROOT LINE --kP X --donor RUN --kb-list kb1,kb2,...  [--tier T1 --cap C ...]
                                     (the list may run up or down in kappa_beta; every member starts from its donor's
                                     FINAL state = the last validated state of the donor's folder at that moment)
    python campaign.py line-advance ROOT LINE                   (lane worker, after a line member's FINAL)
    python campaign.py e-ref RUN                                -> time-averaged E, E_turb over the statistics window
    python campaign.py workers ROOT --workers h200:2,rtx:1 [--camp CAMPAIGN_PY]  -> worker folders + queue commands
    python campaign.py reopen RUN [RUN ...] --t-end T [--cap C] [--dry-run] [--force] [--queue-rank NN]  -> reopen FINAL
                                     subcritical runs under the current rules (history in point.json, segments up to T,
                                     automatic extensions up to C, todo entry) after a disk check; idempotent
    python campaign.py recheck-decay RUN [RUN ...] [--apply]    -> the current decay rules on FINAL runs (dry run by
                                     default); a run they call "decayed" gets that outcome, the old one goes to history
Subcritical rules "stationarity-3" (Will 2026-12-14/15/18; new subcritical runs and reopened ones; point.json subcrit.rules):
    t_init 1e4; window, verdict and extensions from runs/tools/stationarity.assess_subcrit (MSER window start, length
    >= 3000 and >= 20 tau_int, halves drift of Q and max_y dBx, switch count): settled -> FINAL "saturated"; else
    +2000 per extension up to the cap (3e4, or reopen --cap) -> FINAL "not settled (cap)" with the failing tests.
    Decay rules of runs with point.json subcrit.decay (DECAY_RULES, frozen): "decayed" on E_turb - E_xline, and the
    late-decay test (task pilot_fixes_and_round2, 2026-12-18); runs without it keep the rules of 2026-12-06/08.

Chains: segments of SEG = 100 R/vA (multiple of every save_time), white noise 1e-5 seed 257 (1e-3 is NOT linear on
these grids: |X_k| = amplitude on every mode gives E(0) = 0.6 at 1e-5 on T2, i.e. 6e3 at 1e-3, above saturation).
Initial length (rule 8): t_init = ceil_SEG(T_SAT_C / gamma_damped + 50 + T_STAT): saturation (Q first reaches half
its late median) was at t_sat = (12.5-17.3) / gamma_damped for the five Stage 3e anchors -> T_SAT_C = 15.
Extension rule (assess; statistics always counted from the MEASURED saturation, t_s = t_sat + 50 rounded up to 10):
    EARLY_STOP -> final (runaway). Else extend by EXT (rounded to segments) while any of
      T_stat = t_end - t_s < T_STAT;  rel. error of <Q/Q_MHD> (tau_int) > 10 %;  |drift_z| > 3 and relative drift
      > 10 % (zpinch_runtools.drift_z);  two-state (both labels present) with < 10 switches;
    up to t_end = t_s + T_STAT_MAX.

Scan grid: kappaP = 0.4 x 2^(n/4), n = 0..10;  kappaBeta = (0.05/sqrt 2) x 2^(m/2), m = 0..11.
Production = linearly unstable points:
    interchange   kappaP (1 + kappaBeta) > 2
    m = 1         2 kappaBeta kappaP > 1      ("supercritical")
regime: 'supercritical' (m=1 unstable; tier T2), 'interchange' (only interchange; tier T1).
Growth rates from the SPEC dispersion relation on the box's allowed modes (kx = 0.5 i, ky = j >= 1, kz = k,
|i| <= Kx, j <= Ky, |k| <= Kz of the tier's grid):  c w^4 + w^2 [kap c N^2 - (1+c) kz^2] + kz^2 (kz^2 - kap N0^2) = 0,
kap = ky^2/kperp^2, c = 1 + 1/kb, N^2 = 2 kb/(1+kb) (kP(1+kb) - 2), N0^2 = 2 kb kP.  gamma_ideal = max Im w;
gamma_damped = max (Im w - nu_perp kperp^8 - nu_z kz^8) (the same hyperdissipation acts on all four fields, so it
shifts every eigenvalue of a mode by exactly its rate). Points with gamma_damped < 0.05 are flagged 'slow'.
"""
import argparse
import csv
import json
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TIERS = {
    "T1": dict(nx=256, ny=128, nz=256, nu_z=7.5e-14),
    "T2": dict(nx=256, ny=128, nz=512, nu_z=5.9e-16),
    "T3": dict(nx=256, ny=128, nz=768, nu_z=3.4e-17),
}
NU_PERP = 4e-11
T_INIT = 500.0
SEG = 100.0
T_SAT_C, T_STAT, T_STAT_MAX, EXT = 15.0, 400.0, 1500.0, 500.0
T0_OFFSET = 50.0       # statistics from t_sat + T0_OFFSET (rounded up to 10), as f_analyse --t0 auto
# tiny-grid tests only: CAMPAIGN_TEST_RULE="T_STAT,T_STAT_MAX,EXT,T0_OFFSET" overrides the extension rule
if os.environ.get("CAMPAIGN_TEST_RULE"):
    T_STAT, T_STAT_MAX, EXT, T0_OFFSET = (float(x) for x in os.environ["CAMPAIGN_TEST_RULE"].split(","))
LANE = os.path.join(HERE, "lane_worker.sh")
# on-disk sizes (ZFS compresses the padded zeros of a state; outputs are incompressible): measured 2026-11-16
DISK_STATE = dict(T1=0.080, T2=0.159, T3=0.24)      # GB on disk per state.nc (T3 scaled)
DISK_OUT = dict(T1=0.0144, T2=0.0177, T3=0.0210)    # GB per 100 R/vA, all run-time outputs incl. Stage 4b
                                                   # spectra and zp_kxky (T1 measured, T2/T3 scaled) and
                                                   # output.kyenv.nc (D1a, +0.0015; added 2026-12-06)
DISK_SNAP = dict(T1=0.038, T2=0.079, T3=0.118)     # GB: float32 snapshot in a summary .nc (optional)
DISK_FIXED = 0.003                                 # GB per run: summary without snapshot, logs, inputs
AMP, SEED = 1e-5, 257
CHAIN = os.path.join(HERE, "chain_run.sh")
ENERGY = '{name = "energy", options = {invariants = true, stop_dt_min = 1e-05, stop_persist_time = 5.0}}'
# zp_envelopes (D1a, output.kyenv.nc): production = the nine §1 variables + the three §1b curvature correlations,
# save 25, sample 1 (~0.37 MB/record after zlib on T1/T2, ~1.5 MB per 100 R/vA; confirmed by Will 2026-12-01).
# The "test" cadence has it with the default nine variables.
KYENV_PRODUCTION = True
KYENV = ('{name = "zp_envelopes", options = {variables = ["env_Phi", "env_dyPhi", "env_Psi", "env_dyPsi", '
         '"env_dBpar", "env_upar", "flux_Psi", "flux_upar_R", "flux_upar_M", "corr_Phi_C", "corr_Psi_C_re", '
         '"corr_Psi_C_im"]}}')
# (output name, save_time, sample_time or None, diagnostics); "test" = scaled cadence for tiny-grid chain tests
CADENCE = {
    "production": [("0d", 0.1, None, [ENERGY, '{name = "zp_scalars"}']),
                   ("1d", 1.0, None, ['{name = "zp_spectra"}', '{name = "zp_profiles"}']),
                   ("maps", 5.0, 0.5, ['{name = "zp_maps"}', '{name = "zp_kxky"}']), ("kpar", 5.0, None, ['{name = "zp_kpar"}']),
                   ("slices", 10.0, None, ['{name = "zp_slices"}']), ("kyt", 1.0, None, ['{name = "zp_kytransfer"}']),
                   ("kytavg", 25.0, 1.0, ['{name = "zp_streamer_kzkx"}']), ("shells", 5.0, None, ['{name = "zp_shells"}'])]
                  + ([("kyenv", 25.0, 1.0, [KYENV])] if KYENV_PRODUCTION else []),
    "test": [("0d", 0.1, None, [ENERGY, '{name = "zp_scalars"}']),
             ("1d", 1.0, None, ['{name = "zp_spectra"}', '{name = "zp_profiles"}']),
             ("maps", 2.5, 0.5, ['{name = "zp_maps"}', '{name = "zp_kxky"}']), ("kpar", 2.5, None, ['{name = "zp_kpar"}']),
             ("slices", 5.0, None, ['{name = "zp_slices"}']), ("kyt", 1.0, None, ['{name = "zp_kytransfer"}']),
             ("kytavg", 5.0, 1.0, ['{name = "zp_streamer_kzkx"}']), ("shells", 2.5, None, ['{name = "zp_shells"}']),
             ("kyenv", 5.0, 1.0, ['{name = "zp_envelopes"}'])],
}


# ---------------------------------------------------------------------------------------------------------------
# Subcritical campaign (tasks/subcritical_tooling_claude_code_task.md; decisions confirmed by Will 2026-12-04/06).
# All of it is keyed on point.json fields that prod4 runs do not have ("ic", "mode": "subcrit", "line"), so the
# prod4 behaviour (make / extend / assess / lanes with default options) is unchanged.
# ---------------------------------------------------------------------------------------------------------------
SUBCRIT = dict(t_init=1500.0, t_stat=1000.0, t_stat_max=4000.0, ext=500.0)
T_STAT_MIN = {"kick": 500.0, "kick+streamer": 500.0, "continuation": 300.0, "scaled": 300.0}
KICK = dict(kperp_max=3.0, kz_max=2.0, partition=[0.25, 0.25, 0.25, 0.25])
STREAMER_A, STREAMER_R = 1.2, 9.0                    # streamer-seeded kick defaults (--streamer A,R)
# Reference energy of both decay rules (Will 2026-12-06): E_turb at t = T_REF after the start (after the fast initial
#   adjustment: an E_ref kick loses ~96 % of its energy to hyperdissipation within 5 R/vA, runs/review/
#   subcrit_kick_budget.txt), not E_turb(t = 0). Times are counted from the run's start (kicks; continuations with
#   reset_time = true).
T_REF = 50.0
# "decayed" (§0): t_end >= DECAY_T_MIN; over [t_end - DECAY_WIN, t_end]: log-linear slope of E_turb < 0 and
#   E_turb(t_end) < DECAY_FRAC x E_turb(T_REF). No max_y dBx condition (Will 2026-12-07): the mean line
#   (k_x = k_z = 0) has k_par = 0 and hyperviscous damping ~4e-11 at k_y = 1, so a streamer stays frozen when the
#   turbulence dies (line members <max_y dBx> ~3.7, kick + streamer runs could otherwise never be "decayed");
#   outcome() records dbx_end and fossil_streamer instead. DBX_MAX stays in "decaying" and in _cap_may_advance.
#   Fossil hold (Will 2026-12-08, insurance): a streamer without turbulence is not stationary (d upar/dt contains
#   kb kP dBx) and the turbulence may come back, so if max_y dBx >= DBX_MAX at the current record, "decayed" fires only
#   if the decayed condition (slope < 0 over the 200 before, E_turb < DECAY_FRAC x E_turb(T_REF)) also held at the
#   last record at or before t_end - FOSSIL_HOLD (recomputed from the same data, no stored state; not held there,
#   e.g. before the start -> no "decayed"). Without a streamer at the current record: unchanged.
DECAY_T_MIN, DECAY_WIN, DECAY_FRAC = 300.0, 200.0, 1e-3
FOSSIL_HOLD = 300.0
# "decaying" (Will 2026-12-06): t_end >= DECAYING_T_MIN; over [max(t_end - DECAYING_WIN, T_REF), t_end] (the fit never
#   includes the initial adjustment before T_REF): slope of ln E_turb < 0 at more than DECAYING_NSIG sigma, fitted
#   rate -slope >= DECAYING_MIN_RATE, and max_y dBx < DBX_MAX at every record. sigma: moving-block bootstrap of the
#   OLS residuals (blocks of BOOT_BLOCK R/vA, BOOT_N resamples, fixed seed BOOT_SEED: deterministic); the earlier
#   white-noise formula x sqrt(2 tau_int) underestimated sigma for correlated noise (7/400 false 3 sigma on AR(1)).
#   The same significance test (no significant negative trend; no minimum rate) decides whether a "not saturated
#   (cap)" line member may advance (together with <max_y dBx> >= DBX_MAX over that window).
#   Persistence (Will 2026-12-06): "decaying" fires only if it also held at the previous check (the end time of the
#   previous validated segment, read from its SEG_OK; checks run after every segment): decay_verdict_checked. The
#   previous verdict is recomputed from the same (immutable) segment data, so no state is kept between checks.
#   "decayed" fires at once.
DECAYING_T_MIN, DECAYING_WIN, DECAYING_NSIG = 500.0, 500.0, 3.0
# DECAYING_MIN_RATE = ln 2 / 500 per R/vA (at least a halving per window; Will 2026-12-06): saturated interchange-only
#   prod4 runs (no streamer, smooth E_turb) show significant "trends" of 4e-6..7e-4 per R/vA over 500-windows
#   (runs/review/subcrit_realdata_decaying.txt), all below it.
DECAYING_MIN_RATE = float(np.log(2.0) / 500.0)
BOOT_BLOCK, BOOT_N, BOOT_SEED = 50.0, 2000, 12345
DBX_MAX = 0.5
# E_ref: energy scale of the kicks (Will 2026-12-06), recorded in every subcrit point.json ("e_ref")
E_REF = dict(value=238.4293, error=68.475, run="runs/prod4/P04B09-T2-k8", kP=0.8, kb=0.8, tier="T2",
             window=[120.0, 1700.0], e_turb=217.3316,
             definition="time average of the box-averaged total energy E (energy diagnostic, output.0d, all four "
                        "fields, mean line included) of the reference run over its statistics window [t_s, t_end], "
                        "t_s = t_sat + 50 rounded up to 10 (assess rule); error = zpinch_runtools.mean_and_error on the "
                        "0.1 grid; e_turb = the same average of E_turb = E - E_line; computed by `campaign.py e-ref "
                        "RUN` (2026-12-06)")
# Decay rules of "stationarity-3" (Will 2026-12-18, tasks/pilot_fixes_and_round2_task.md 1.1), frozen in point.json
#   subcrit.decay at make / reopen; E_nz = E_turb - E_xline, E_xline = energy of the k_y = k_z = 0 modes (Stage A's
#   defs.e_xline): one box-scale dBpar(x) mode there is undamped and kept E_turb at >= 0.12 of E_turb(50) in two dead
#   pilot runs.
#   1. the "decayed" rule above reads E_nz instead of E_turb, also in its reference at T_REF;
#   2. late-decay test, at every check (end of a validated segment) t_c >= t_min, over the last win = 300 R/vA:
#        (a) |mean Q/Q_MHD| < q_frac x its largest such mean so far, (b) mean E_nz < e_frac x its largest so far ("so
#        far" = the windows ending at this and the earlier checks >= t_min), (c) max_y dBx < dbx_max throughout.
#      All three -> "decayed" at once. (a) and (b) with a streamer (not (c)): the fossil hold, i.e. "decayed" only if
#      (a) and (b) also held at the last check at or before t_c - hold. No absolute Q threshold (quiet prod4 runs have
#      Q ~ 1e-7 with steady energy).
#   "decaying" is unchanged (E_turb).
DECAY_RULES = dict(energy="E_turb - E_xline", t_min=500.0, win=300.0, q_frac=1e-2, e_frac=1e-2, dbx_max=DBX_MAX,
                   hold=FOSSIL_HOLD)
TRANSIENT_BLOCK = 50.0    # outcome.transient: block means of the plateau fit
# Subcritical statistics rules "stationarity-3" (Will 2026-12-14, tasks/stageA_fixes_and_subcrit_rules_task.md section 0;
#   switch test revised 2026-12-15, tasks/subcrit_rules_fix2_task.md section 2; drift guard 2026-12-18):
#   new subcritical runs (make --mode subcrit) and reopened ones carry point.json subcrit = {rules, t_init, ext, cap,
#   params (stationarity.RULES at make / reopen time), decay (DECAY_RULES), t_stat_min}; assess then takes the window, the verdict and the
#   extensions from stationarity.assess_subcrit. Runs without subcrit.rules keep the rules of 2026-12-04..08 (SUBCRIT
#   above). Test override (tiny grids only): CAMPAIGN_TEST_STAT="T_INIT,EXT,CAP,MIN_WINDOW,BLOCK[,N_TAU]"
#   (min_dwell = 2 BLOCK, turn_hold = BLOCK, as in the real rules).
SUBCRIT_RULES = "stationarity-3 (2026-12-18)"        # == stationarity.RULES_VERSION (checked in subcrit_rules())
SUBCRIT_STAT = dict(t_init=1.0e4, ext=2000.0, cap=3.0e4)
if os.environ.get("CAMPAIGN_TEST_STAT"):
    _w = [float(x) for x in os.environ["CAMPAIGN_TEST_STAT"].split(",")]
    SUBCRIT_STAT = dict(t_init=_w[0], ext=_w[1], cap=_w[2])
    _STAT_TEST = dict(min_window=_w[3], block=_w[4], min_dwell=2 * _w[4], turn_hold=_w[4], **(dict(n_tau=_w[5]) if len(_w) > 5 else {}))
else:
    _STAT_TEST = {}
# reopen: disk check (Hydra has no quota command). "GB" here = GiB (2^30 bytes), the G of `du -sh` and of ZFS quotas.
DISK_QUOTA_GB = float(os.environ.get("DISK_QUOTA_GB", 150.0))      # quota of the home folder (Will to confirm)
DISK_RESERVE_GB = float(os.environ.get("DISK_RESERVE_GB", 5.0))    # must stay free (also covers the second state.nc a
                                                                   # running segment holds, ~0.1-0.2 GB per worker)
DISK_DU_TIMEOUT = float(os.environ.get("DISK_DU_TIMEOUT", 900.0))  # s; du -s of the home folder took 108 s (15 Dec 2026)
DISK_MB100 = dict(T1=15.0, T2=18.1, T3=21.5)                       # MB (1e6) per 100 R/vA of a run without measurable
                                                                   # segments (pilot, 2026-12-15; T3 scaled)
STREAMER_TOL = 0.25                                  # outcome: fraction of time with |max_y dBx - n| < STREAMER_TOL
BISECT_DEPTH = 2                                     # bisection levels in log kappa_beta at a line's edge
DONOR_STATE = "donor_state.nc"                       # copy of the donor's final validated state in the run folder
# tiny-grid tests only: CAMPAIGN_TEST_DECAY="DECAY_T_MIN,DECAY_WIN,DECAYING_T_MIN,DECAYING_WIN,T_INIT,T_STAT,
#   T_STAT_MAX,EXT,T_STAT_MIN[,T_REF[,BOOT_BLOCK[,FOSSIL_HOLD]]]"; CAMPAIGN_TEST_FORCE_DECAY="run_id,run_id": check-decay reports
#   "decayed" for those runs at their first check (to test the line logic deterministically)
if os.environ.get("CAMPAIGN_TEST_DECAY"):
    _v = [float(x) for x in os.environ["CAMPAIGN_TEST_DECAY"].split(",")]
    DECAY_T_MIN, DECAY_WIN, DECAYING_T_MIN, DECAYING_WIN = _v[:4]
    SUBCRIT = dict(t_init=_v[4], t_stat=_v[5], t_stat_max=_v[6], ext=_v[7])
    T_STAT_MIN = {k: _v[8] for k in T_STAT_MIN}
    if len(_v) > 9:
        T_REF = _v[9]
    if len(_v) > 10:
        BOOT_BLOCK = _v[10]
    if len(_v) > 11:
        FOSSIL_HOLD = _v[11]
        DECAY_RULES["hold"] = FOSSIL_HOLD


def grid_points():
    for n in range(11):
        for m in range(12):
            kP = 0.4 * 2 ** (n / 4)
            kb = 0.05 / np.sqrt(2) * 2 ** (m / 2)
            yield n, m, kP, kb


def growth(kP, kb, tier):
    T = TIERS[tier]
    Kx, Ky, Kz = ((T[k] - 1) // 3 for k in ("nx", "ny", "nz"))
    kx = 0.5 * np.arange(-Kx, Kx + 1)
    ky = np.arange(1, Ky + 1, dtype=float)
    kz = np.arange(0, Kz + 1, dtype=float)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = KX**2 + KY**2
    kap = KY**2 / k2
    c = 1 + 1 / kb
    N2 = 2 * kb / (1 + kb) * (kP * (1 + kb) - 2)
    N02 = 2 * kb * kP
    a, b, cc = c, kap * c * N2 - (1 + c) * KZ**2, KZ**2 * (KZ**2 - kap * N02)
    disc = np.sqrt((b * b - 4 * a * cc).astype(complex))
    gam = np.zeros(k2.shape)
    for s in (+1, -1):
        w = np.sqrt((-b + s * disc) / (2 * a))
        gam = np.maximum(gam, np.abs(w.imag))
    damp = NU_PERP * k2**4 + T["nu_z"] * KZ**8
    i = np.unravel_index(np.argmax(gam), gam.shape)
    j = np.unravel_index(np.argmax(gam - damp), gam.shape)
    return (float(gam[i]), (KX[i], KY[i], KZ[i]), float((gam - damp)[j]), (KX[j], KY[j], KZ[j]))


def points(write=True):
    rows = []
    for n, m, kP, kb in grid_points():
        inter = kP * (1 + kb) > 2
        m1 = 2 * kb * kP > 1
        if not (inter or m1):
            continue
        regime = "supercritical" if m1 else "interchange"
        tier = "T2" if m1 else "T1"
        g, mode, gd, moded = growth(kP, kb, tier)
        rows.append(dict(run_id=f"P{n:02d}B{m:02d}-{tier}-k8", n=n, m=m, kappaP=round(kP, 6),
                         kappaBeta=round(kb, 6), regime=regime, tier=tier, interchange_unstable=int(inter),
                         m1_unstable=int(m1), N0sq=round(2 * kb * kP, 5), gamma_ideal=round(g, 4),
                         mode_ideal="%g/%g/%g" % mode, gamma_damped=round(gd, 4), mode_damped="%g/%g/%g" % moded,
                         slow=int(gd < 0.05), t_init=T_INIT))
    if write:
        with open(os.path.join(HERE, "campaign_points.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return rows


def t_initial(gamma_damped, seg=SEG):
    return float(np.ceil((T_SAT_C / gamma_damped + 50.0 + T_STAT) / seg) * seg)


def segment_toml(cfg, tfinal, prev):
    """input.toml of one chain segment; prev = previous segment name (restart from ../prev/state.nc) or None."""
    outs = []
    for name, save, sample, diags in CADENCE[cfg["cadence"]]:
        outs.append(f"[output.{name}]\nsave_time = {save!r}\n" + (f"sample_time = {sample!r}\n" if sample else "")
                    + f"diags = [{', '.join(diags)}]\n")
    ic = cfg.get("ic")
    donor = bool(ic and ic.get("donor"))
    rst = (f'restart_from = "../{prev}/state.nc"\n' if prev else "") + \
        "write_restart_file = true\nwrite_steps = 1000000000  # no periodic restarts: only the final (validated) one\n"
    if donor and not prev:      # first segment of a continuation / scaled run: start from the donor copy at t = 0
        rst = f'restart_from = "../{DONOR_STATE}"\nreset_time = true  # time counted from the donor state\n' + \
            (f"scale_fields = {[float(x) for x in ic['scale_fields']]!r}\n"
             if any(float(x) != 1.0 for x in ic["scale_fields"]) else "") + rst
    if ic and ic.get("kick"):
        k = ic["kick"]
        init = (f'method = "kick"{"  # ignored: restart" if prev else ""}\nenergy = {k["energy"]!r}\n'
                f'kperp_max = {k["kperp_max"]!r}\nkz_max = {k["kz_max"]!r}\n'
                f'partition = {[float(x) for x in k["partition"]]!r}\nrand_seed = {k["seed"]}\n'
                f'streamer_amp = {k["streamer_amp"]!r}\nstreamer_upar_ratio = {k["streamer_upar_ratio"]!r}\n'
                + (f'kick_nz = {k["nz"]}  # field drawn on the nz = {k["nz"]} grid, zero-padded in k_z\n' if k.get("nz")
                   else ""))
    else:
        init = (f'method = "white_noise"{"  # ignored: restart" if prev or donor else ""}\n'
                f'amplitude = {cfg["amplitude"]!r}\nrand_seed = {cfg["seed"]}\n')
    return f"""# {cfg['run_id']} (campaign.py chain segment; restart chain run by run.sh = chain_run.sh)
[setup]
system = "ZPinchFourier"
solver = "FourierSolver"
precision = "double"
linear = false

[dimensions]
nx = {cfg['nx']}
ny = {cfg['ny']}
nz = {cfg['nz']}

[parameters]
kb = {cfg['kb']!r}
kP = {cfg['kP']!r}

[timestepping]
method = "ssprk3e"

[time]
dt_max = 0.01
tfinal = {tfinal!r}  # duration of this run/segment
max_cfl = 0.5

[hyperdissipation]
kperp = {cfg['nu_perp']!r}
kperp_power = 4
kz = {cfg['nu_z']!r}
kz_power = 4

[init]
{init}
[output]
write_steps = 500

{chr(10).join(outs)}
[restart]
{rst}"""


def seg_names(run):
    """segment folders tNNNN (and tNNNNN from t = 10000: reopened subcritical runs) in numeric order (for 4-digit names
    the same order as before)."""
    return sorted((d for d in os.listdir(run) if len(d) in (5, 6) and d[0] == "t" and d[1:].isdigit()),
                  key=lambda d: int(d[1:]))


def add_segments(run, cfg, t_end):
    segs = seg_names(run)
    t_last = int(segs[-1][1:]) if segs else 0
    prev = segs[-1] if segs else None
    seg = cfg["seg"]
    for _, save, _, _ in CADENCE[cfg["cadence"]]:
        if abs(seg / save - round(seg / save)) > 1e-9:
            raise SystemExit(f"segment length {seg} is not a multiple of save_time {save}")
    new = []
    t = t_last
    while t + 1e-9 < t_end:
        t += seg
        name = f"t{int(round(t)):04d}"
        os.makedirs(os.path.join(run, name))
        with open(os.path.join(run, name, "input.toml"), "w") as fh:
            fh.write(segment_toml(cfg, float(seg), prev))
        new.append(name)
        prev = name
    shutil.copy(CHAIN, os.path.join(run, "run.sh"))
    return new


def make(a):
    run = os.path.abspath(a.run)
    if os.path.exists(run):
        raise SystemExit(f"{run} exists: refusing to overwrite (use extend)")
    if a.point:
        r = next((r for r in points(write=False) if r["run_id"].startswith(a.point)), None)
        if r is None:
            raise SystemExit(f"no campaign point {a.point}")
        kP, kb, tier, rid = float(r["kappaP"]), float(r["kappaBeta"]), r["tier"], r["run_id"]
    else:
        kP, kb, tier = a.kP, a.kb, a.tier
        rid = a.run_id or os.path.basename(run)
    T = dict(TIERS[tier])
    if a.grid:
        T["nx"], T["ny"], T["nz"] = (int(x) for x in a.grid.split(","))
    gd = growth(kP, kb, tier)[2]          # on the tier's production grid
    cfg = dict(run_id=rid, kP=kP, kb=kb, tier=tier, nx=T["nx"], ny=T["ny"], nz=T["nz"],
               nu_perp=a.nu_perp if a.nu_perp is not None else NU_PERP,
               nu_z=a.nu_z if a.nu_z is not None else T["nu_z"], seg=a.seg, cadence=a.cadence,
               amplitude=AMP, seed=SEED, gamma_damped=round(gd, 4), auto_extend=bool(a.auto_extend))
    ic_type = getattr(a, "ic", None)
    mode = getattr(a, "mode", "prod") or "prod"
    if ic_type:
        cfg["ic"] = make_ic(a, ic_type)
    if mode == "subcrit":
        tsm = a.t_stat_min if getattr(a, "t_stat_min", None) is not None else T_STAT_MIN.get(ic_type or "kick")
        cfg.update(mode="subcrit", decay_check=True, subcrit=subcrit_rules(tsm, getattr(a, "cap", None)),
                   e_ref=dict(E_REF))
        if cfg.get("ic", {}).get("kick"):
            cfg["ic"]["kick"]["energy_over_e_ref"] = cfg["ic"]["kick"]["energy"] / E_REF["value"]
    elif getattr(a, "cap", None) is not None:
        raise SystemExit("make --cap is for --mode subcrit only")
    if getattr(a, "line", None):
        cfg["line"] = a.line
    if a.t_end == "auto":
        t_end = min(cfg["subcrit"]["t_init"], cfg["subcrit"]["cap"]) if mode == "subcrit" else t_initial(gd, a.seg)
    else:
        t_end = float(a.t_end)
    if mode == "subcrit" and getattr(a, "cap", None) is not None and cfg["subcrit"]["cap"] < t_end - 1e-9:
        raise SystemExit(f"make: --cap {cfg['subcrit']['cap']:g} is below --t-end {t_end:g}")
    kick = cfg.get("ic", {}).get("kick") or {}
    if kick.get("nz") and not (kick["nz"] <= cfg["nz"] and 3 * kick["kz_max"] < kick["nz"]):
        raise SystemExit(f"--kick-nz {kick['nz']}: must be <= the run's nz {cfg['nz']} and hold |k_z| <= {kick['kz_max']:g}")
    cfg["t_init"] = t_end
    if getattr(a, "dry_run", False):
        return make_dry_run(a, run, cfg, t_end)
    os.makedirs(run)
    try:
        if cfg.get("ic", {}).get("donor"):
            copy_donor_state(cfg["ic"]["donor"], run)
        write_point(run, cfg)
        new = add_segments(run, cfg, t_end)
    except BaseException:
        shutil.rmtree(run, ignore_errors=True)
        raise
    print(f"{run}: {rid} kP {kP:.4f} kb {kb:.4f} {tier} grid {cfg['nx']}x{cfg['ny']}x{cfg['nz']} gamma_d {gd:.3f}; "
          f"segments {new[0]}..{new[-1]} (t_end {t_end:g})"
          + (f"; ic {cfg['ic']['type']}" if "ic" in cfg else "") + (f"; mode {mode}" if mode != "prod" else ""))
    donor_note(cfg)
    if getattr(a, "enqueue", False):
        enqueue(os.path.dirname(run), rid, tier, getattr(a, "rank", 10))


def donor_note(cfg):
    """print which donor state a continuation starts from (and a warning if the donor is not FINAL: its state is then
    that of an earlier end)."""
    d = cfg.get("ic", {}).get("donor")
    if d:
        pt, g = d["parameters"], (cfg["nx"], cfg["ny"], cfg["nz"])
        dg = (pt["nx"], pt["ny"], pt["nz"])
        print(f"   donor {d['run_id']}: {d['state_src']}, t = {d['t_state']:.4f}, kb {pt['kb']:g} -> {cfg['kb']:g}"
              + ("" if dg == g else f", grid {dg} -> {g} (common modes copied, the others zero)")
              + ("; donor FINAL" if d["final"] else "; WARNING: the donor is NOT FINAL (its state is that of an earlier end)"))


def make_dry_run(a, run, cfg, t_end):
    """make --dry-run: what make would write, without writing anything."""
    sub = cfg.get("subcrit") or {}
    segs = int(np.ceil(t_end / cfg["seg"] - 1e-9))
    print(f"DRY RUN: would make {run}: kP {cfg['kP']:.4f} kb {cfg['kb']:.4f} {cfg['tier']} grid {cfg['nx']}x{cfg['ny']}x"
          f"{cfg['nz']}, {segs} segments to t_end {t_end:g}" + (f", cap {sub['cap']:g}, rules {sub['rules']}" if sub else "")
          + (f", ic {cfg['ic']['type']}" if "ic" in cfg else "") + (f", line {cfg['line']}" if cfg.get("line") else ""))
    k = cfg.get("ic", {}).get("kick")
    if k:
        print(f"   kick: E {k['energy']:g}, seed {k['seed']}, k_perp <= {k['kperp_max']:g}, |k_z| <= {k['kz_max']:g}"
              + (f", drawn on nz = {k['nz']} and zero-padded to nz = {cfg['nz']}" if k.get("nz") else f", drawn on nz = {cfg['nz']}"))
    donor_note(cfg)
    b = DISK_MB100.get(cfg["tier"], max(DISK_MB100.values())) * 1e6 * max(t_end, sub.get("cap", t_end)) / 100.0
    st = DISK_STATE.get(cfg["tier"], max(DISK_STATE.values())) * 1e9
    d = cfg.get("ic", {}).get("donor")
    dn = os.path.getsize(d["state_src"]) if d else 0
    print(f"   disk to the cap: +{(b + st + dn) / 2 ** 30:.2f} GiB (outputs {b / 2 ** 30:.2f}, final state, donor copy)"
          + ("; would be enqueued: todo/" + f"{cfg['tier']}/{getattr(a, 'rank', 10):02d}_{cfg['run_id']}"
             if getattr(a, "enqueue", False) else ""))
    if getattr(a, "enqueue", False) and _queue_entries(os.path.dirname(run), cfg["run_id"]):
        print(f"   WARNING: {cfg['run_id']} already has a queue entry: it would not be enqueued again")


def _stationarity():
    """runs/tools/stationarity.py (single source of the subcritical rules; also used by zp_analysis A8)."""
    _imports()
    import stationarity
    if stationarity.RULES_VERSION != SUBCRIT_RULES:
        raise SystemExit(f"stationarity.py rules {stationarity.RULES_VERSION!r} != campaign.py {SUBCRIT_RULES!r}")
    return stationarity


def subcrit_rules(t_stat_min, cap=None):
    """point.json "subcrit" entry of the current rules: {rules, t_init, ext, cap, t_stat_min, params, decay},
    decay = DECAY_RULES, params = stationarity.RULES (+ CAMPAIGN_TEST_STAT overrides) frozen into the run, so a later change of the module defaults
    never changes a run's rules silently. cap: end of the automatic extensions (reopen --cap; default SUBCRIT_STAT)."""
    st = _stationarity()
    cap = float(SUBCRIT_STAT["cap"] if cap is None else cap)
    params = dict(st.RULES, **_STAT_TEST)
    params.update(t_init=SUBCRIT_STAT["t_init"], ext=SUBCRIT_STAT["ext"], cap=cap)
    return dict(rules=SUBCRIT_RULES, t_init=SUBCRIT_STAT["t_init"], ext=SUBCRIT_STAT["ext"], cap=cap,
                t_stat_min=float(t_stat_min), params=params, decay=dict(DECAY_RULES))


def write_point(run, cfg):
    """point.json, atomically (json indent 1: chain_run.sh greps '"auto_extend": true' / '"decay_check": true')."""
    tmp = os.path.join(run, "point.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(cfg, fh, indent=1)
    os.replace(tmp, os.path.join(run, "point.json"))


def final_state(run):
    """(path, time) of a chain's final validated state: state.nc of its last SEG_OK segment."""
    done = [x for x in seg_names(run) if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    if not done or not os.path.exists(os.path.join(run, done[-1], "state.nc")):
        raise SystemExit(f"{run}: no validated state (last SEG_OK segment without state.nc)")
    return os.path.join(run, done[-1], "state.nc"), float(open(os.path.join(run, done[-1], "SEG_OK")).read().split()[0])


def make_ic(a, ic_type):
    """the "ic" provenance entry of point.json (kick options or donor run, scale factors)."""
    ic = dict(type=ic_type, kick=None, donor=None, scale_fields=[1.0, 1.0, 1.0, 1.0])
    if ic_type in ("kick", "kick+streamer"):
        if a.kick_energy is None:
            raise SystemExit("--ic kick needs --kick-energy E (box energy; E_ref from `campaign.py e-ref RUN`)")
        sa, sr = ((float(x) for x in a.streamer.split(",")) if a.streamer else (STREAMER_A, STREAMER_R)) \
            if ic_type == "kick+streamer" else (0.0, 0.0)
        part = [float(x) for x in a.kick_partition.split(",")] if a.kick_partition else KICK["partition"]
        ic["kick"] = dict(energy=float(a.kick_energy), kperp_max=float(a.kick_kperp_max), kz_max=float(a.kick_kz_max),
                          partition=part, seed=int(a.kick_seed), streamer_amp=sa, streamer_upar_ratio=sr)
        if getattr(a, "kick_nz", None):        # field drawn on another (coarser) k_z grid: the same on T1 and T2
            ic["kick"]["nz"] = int(a.kick_nz)
        if a.donor:
            raise SystemExit("--donor is for --ic continuation|scaled")
    elif ic_type in ("continuation", "scaled"):
        if not a.donor:
            raise SystemExit(f"--ic {ic_type} needs --donor RUN")
        drun = os.path.abspath(a.donor)
        src, t_src = final_state(drun)
        dp = json.load(open(os.path.join(drun, "point.json")))
        ic["donor"] = dict(run_id=dp["run_id"], run=drun, state_src=src, t_state=t_src, state=DONOR_STATE,
                           final=os.path.exists(os.path.join(drun, "FINAL")),
                           parameters={k: dp.get(k) for k in ("kP", "kb", "tier", "nx", "ny", "nz", "nu_perp", "nu_z")})
        if a.scale:
            ic["scale_fields"] = [float(x) for x in a.scale.split(",")]
            if len(ic["scale_fields"]) != 4:
                raise SystemExit("--scale needs four factors s_Phi,s_Psi,s_dBpar,s_upar")
        if ic_type == "scaled" and not a.scale:
            raise SystemExit("--ic scaled needs --scale s1,s2,s3,s4")
    else:
        raise SystemExit(f"unknown --ic {ic_type}")
    return ic


def copy_donor_state(donor, run):
    """copy the donor's final validated state into RUN/donor_state.nc (the donor folder is only read)."""
    dst = os.path.join(run, DONOR_STATE)
    shutil.copyfile(donor["state_src"], dst + ".tmp")
    if os.path.getsize(dst + ".tmp") != os.path.getsize(donor["state_src"]):
        raise SystemExit(f"copy of {donor['state_src']} incomplete")
    os.replace(dst + ".tmp", dst)


def enqueue(root, rid, tier, rank=10):
    """ROOT/queue/todo/<tier>/NN_<run_id> (claimed by lane workers in name order; line points use rank 0)."""
    q = os.path.join(root, "queue")
    for d in ("todo/T1", "todo/T2", "todo/T3", "claimed", "done", "failed"):
        os.makedirs(os.path.join(q, d), exist_ok=True)
    known = {e.split("_", 1)[1] for d in ("todo/T1", "todo/T2", "todo/T3", "claimed", "done", "failed")
             for e in os.listdir(os.path.join(q, d)) if "_" in e and not e.endswith(".owner")}
    if rid in known:
        print(f"   {rid} already in {q}: not enqueued again")
        return
    with open(os.path.join(q, "todo", tier, f"{int(rank):02d}_{rid}"), "w") as fh:
        fh.write(rid + "\n")
    print(f"   enqueued {q}/todo/{tier}/{int(rank):02d}_{rid}")


def extend(a):
    run = os.path.abspath(a.run)
    if os.path.exists(os.path.join(run, "EARLY_STOP")):
        raise SystemExit(f"{run}: EARLY_STOP present (runaway): not extended")
    cfg = json.load(open(os.path.join(run, "point.json")))
    new = add_segments(run, cfg, float(a.t_end))
    print(f"{run}: added {len(new)} segments {new[0] if new else ''}..{new[-1] if new else ''}; "
          f"run.sh updated; resubmit the folder")


def _imports():
    """the same sys.path additions as assess (reference curvy3d diagnostics, runs/tools, flucs/src)."""
    import sys
    for p in (os.path.join("~/flucs_work", "reference", "curvy3d"), "~/flucs_work/runs/tools", "~/flucs_work/flucs/src"):
        if os.path.expanduser(p) not in sys.path:
            sys.path.insert(0, os.path.expanduser(p))


def subcrit_series(run, cfg):
    """
    Decay / outcome series of a chain from its finished (SEG_OK) segments, at the zp_profiles (output.1d) times:
      E_turb = E - E_line:  E from the energy diagnostic (output.0d, box average, interpolated to the 1d times;
        both are time-based outputs with commensurate save times), E_line = energy of the mean-field line
        k_x = k_z = 0 from zp_profiles line_y (all four fields, every k_y > 0 of the line):
        E_line = sum_{k_y > 0} [k_y^2 (|Phi|^2 + |Psi|^2) + c |dBpar|^2 + |upar|^2]   (w = 2 times the 1/2).
      dbx = max_y dBx(y), dBx = -d_y Psibar from line_y (reader mean_profiles, on the run's ny).
    dbx1sq = |dBx_{ky=1}|^2 = |ky Psi_{ky=1}|^2 of the line_y coefficient (real-space amplitude 2 |.|).
      E_xline = energy of the x-line k_y = k_z = 0 (all four fields, both signs of k_x, w = 1; Stage A defs.e_xline):
        1/2 sum_{k_x != 0} [k_x^2 (|Phi|^2 + |Psi|^2) + c |dBpar|^2 + |upar|^2];  E_nz = E_turb - E_xline.
    Returns dict t, E, E_line, E_turb, E_xline, E_nz, dbx, dbx1sq, e_turb0 (= E_turb at the first record, t = 0 for kicks and
    continuations), e_turb_ref (= E_turb at t = T_REF, the decay rules' reference; None before T_REF), and
    (t0d, q) = Q/Q_MHD at the 0d times.
    """
    _imports()
    from flucs.systems.zpinch_fourier.zpinch_readers import load_diag, mean_profiles
    done = [x for x in seg_names(run) if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    if not done:
        raise SystemExit(f"{run}: no finished segment")
    t0, d0 = load_diag([os.path.join(run, x, "output.0d.nc") for x in done], "energy", ["E", "Q_over_QMHD"])
    o = np.argsort(t0, kind="stable")
    t0, e0, q = t0[o], d0["E"][o], d0["Q_over_QMHD"][o]
    mp = mean_profiles([os.path.join(run, x, "output.1d.nc") for x in done], nx=cfg["nx"], ny=cfg["ny"])
    o = np.argsort(mp["t"], kind="stable")
    t1 = np.asarray(mp["t"])[o]
    L = np.asarray(mp["line_y"])[o]                      # (nt, 4, nky), ky_line ascending, ky = 0 first
    ky = np.asarray(mp["ky_line"], float)
    c = 1.0 + 1.0 / cfg["kb"]
    a2 = np.abs(L) ** 2
    pos = ky > 0
    e_line = (ky[pos] ** 2 * (a2[:, 0, pos] + a2[:, 1, pos]) + c * a2[:, 2, pos] + a2[:, 3, pos]).sum(axis=1)
    e_at = np.interp(t1, t0, e0)
    e_turb = e_at - e_line
    kx = np.asarray(mp["kx_line"], float)
    x2, nx0 = np.abs(np.asarray(mp["line_x"])[o]) ** 2, kx != 0
    e_xline = 0.5 * (kx[nx0] ** 2 * (x2[:, 0, nx0] + x2[:, 1, nx0]) + c * x2[:, 2, nx0] + x2[:, 3, nx0]).sum(axis=1)
    dbx = np.asarray(mp["dBx_y"])[o].max(axis=1)
    i1 = int(np.argmin(np.abs(ky - 1.0)))
    dbx1sq = np.abs(ky[i1] * L[:, 1, i1]) ** 2          # |dBx_{ky=1}|^2, line_y coefficient (dBx = -i ky Psi)
    i3 = int(np.argmin(np.abs(ky - 3.0)))
    c3abs = np.abs(ky[i3] * L[:, 1, i3]) if abs(ky[i3] - 3.0) < 1e-9 else None    # |c_3(B)| (shape trend, no rule)
    return dict(t=t1, E=e_at, E_line=e_line, E_turb=e_turb, E_xline=e_xline, E_nz=e_turb - e_xline, dbx=dbx, dbx1sq=dbx1sq, e_turb0=float(e_turb[0]),
                e_turb_ref=e_turb_ref(t1, e_turb), t0d=t0, q=q, c3abs=c3abs)


def e_turb_ref(t, e):
    """E_turb at t = T_REF (linear interpolation between records); None if the series does not reach T_REF."""
    t, e = np.asarray(t, float), np.asarray(e, float)
    if not len(t) or t[0] > T_REF + 1e-9 or t[-1] < T_REF - 1e-9:
        return None
    return float(np.interp(T_REF, t, e))


def log_trend(t, y, block=None, nboot=None, seed=None):
    """
    slope of ln y vs t (OLS) and its error sigma from a moving-block bootstrap of the OLS residuals: blocks of
    BOOT_BLOCK R/vA (in records: ceil(BOOT_BLOCK / median record spacing), at least 2), drawn with replacement
    (start uniform in [0, n - L]) and concatenated to length n, added to the fitted line and refitted; sigma = std
    of the BOOT_N refitted slopes (fixed seed BOOT_SEED: the same series always gives the same sigma). Returns
    (slope, nan) if the window holds fewer than two blocks (no significance test possible: no "decaying" verdict).
    """
    block = BOOT_BLOCK if block is None else block
    nboot = BOOT_N if nboot is None else nboot
    seed = BOOT_SEED if seed is None else seed
    t, ly = np.asarray(t, float), np.log(np.maximum(np.asarray(y, float), 1e-300))
    n = len(t)
    if n < 5:
        return np.nan, np.nan
    tc = t - t.mean()
    stt = float(np.sum(tc ** 2))
    slope = float(np.sum(tc * ly) / stt)
    res = ly - ly.mean() - slope * tc
    L = max(2, int(np.ceil(block / float(np.median(np.diff(t))) - 1e-9)))
    if n < 2 * L:
        return slope, np.nan
    nb = int(np.ceil(n / L))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - L + 1, size=(nboot, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(nboot, nb * L)[:, :n]
    # refit of (fitted line + resampled residuals) with an intercept: slope* = slope + sum(tc r*) / stt (sum tc = 0)
    return slope, float(np.std(slope + res[idx] @ tc / stt, ddof=1))


def _decayed_cond(t, e, t_end, eref):
    """(holds, slope, ratio) of the "decayed" condition at the last record t_end of (t, e): slope of ln E_turb over
    [t_end - DECAY_WIN, t_end] < 0 and E_turb(t_end) < DECAY_FRAC x eref (no time or dBx condition)."""
    w = t >= t_end - DECAY_WIN - 1e-9
    slope = float(np.polyfit(t[w], np.log(np.maximum(e[w], 1e-300)), 1)[0]) if w.sum() >= 2 else np.nan
    ratio = float(e[-1] / eref) if eref else np.nan
    return bool(slope < 0 and ratio < DECAY_FRAC), slope, ratio


def hold_text(info):
    """EARLY_STOP suffix of a "decayed" verdict that passed the fossil hold ('' otherwise)."""
    return (f" fossil_hold={info['fossil_hold']:g} also_decayed_at={info['t_hold']:g}"
            if info.get("hold_ok") else "")


def _late_cond(sr, ends, R):
    """
    the late-decay test (DECAY_RULES 2) at the check ends[-1]; ends = all check times up to it. Window of a check t_c:
    the records in (t_c - win, t_c]. Returns None before t_min, else dict(t, q_ratio = |<Q>| / largest <Q> so far,
    e_ratio = <E_nz> / largest so far, dbx_max in the window, dead = (a) and (b)).
    """
    ends = [x for x in ends if x >= R["t_min"] - 1.0 and x <= ends[-1]]      # 1.0: a check is snapped to a record
    if not ends:
        return None

    def mean(t, x, te):
        m = (t > te - R["win"] + 1e-6) & (t <= te + 0.05)
        return float(x[m].mean()) if m.any() else np.nan
    t0, q, t1 = np.asarray(sr["t0d"]), np.asarray(sr["q"]), np.asarray(sr["t"])
    Q = np.array([mean(t0, q, x) for x in ends])
    E = np.array([mean(t1, np.asarray(sr["E_nz"]), x) for x in ends])
    pq, pe = np.nanmax(Q), np.nanmax(E)
    w = (t1 > ends[-1] - R["win"] + 1e-6) & (t1 <= ends[-1] + 1e-6)
    rq, re_ = (abs(Q[-1]) / pq if pq > 0 else np.nan), (E[-1] / pe if pe > 0 else np.nan)
    return dict(t=float(ends[-1]), q_ratio=float(rq), e_ratio=float(re_), dbx_max=float(np.asarray(sr["dbx"])[w].max()),
                dead=bool(rq < R["q_frac"] and re_ < R["e_frac"]))


def late_decay(sr, ends, R):
    """(holds, info) of the late-decay test with the fossil hold at the check ends[-1] (see DECAY_RULES); info None before
    t_min. With a streamer (max_y dBx >= dbx_max in the window) info carries hold, t_hold, hold_ok."""
    c = _late_cond(sr, ends, R)
    if c is None or not c["dead"]:
        return False, c
    if c["dbx_max"] < R["dbx_max"]:
        return True, c
    prev = [x for x in ends if x <= ends[-1] - R["hold"] + 1.0]
    p = _late_cond(sr, prev, R) if prev else None
    c.update(hold=R["hold"], t_hold=p["t"] if p else None, hold_ok=bool(p and p["dead"]))
    return c["hold_ok"], c


def late_text(info):
    """log text of the late-decay test ('' without it or before its first check)."""
    c = info.get("late")
    if not c:
        return ""
    return (f" late: Q/peak {c['q_ratio']:.2e} E_nz/peak {c['e_ratio']:.2e} max dBx {c['dbx_max']:.3f}"
            + (f" (streamer: fossil hold not passed, t_hold {c['t_hold']})" if c.get("hold_ok") is False else ""))


def decay_verdict(sr, t_end=None, rules=None, t_checks=None, decaying=True):
    """
    ("decayed" | "decaying" | None, info dict) for the series sr (subcrit_series) up to t_end (default: last
    record). Thresholds: module constants DECAY_* / DECAYING_* / DBX_MAX (see their comment). rules = the run's frozen
    point.json subcrit.decay (DECAY_RULES): the "decayed" rule reads E_nz and the late-decay test is applied too, its
    earlier windows ending at the check times t_checks (default: every SEG back from t_end); None: the rules of
    2026-12-06/08 (E_turb, no late test). info["rule"] of a "decayed": "ratio" or "late". decaying=False skips that rule.
    """
    t, e, dbx = sr["t"], sr["E_turb"], sr["dbx"]
    t_end = float(t[-1]) if t_end is None else float(t_end)
    k = t <= t_end + 1e-9
    t, e, dbx = t[k], e[k], dbx[k]
    eref = e_turb_ref(t, e)
    info = dict(t_end=t_end, e_turb0=sr["e_turb0"], t_ref=T_REF, e_turb_ref=eref, e_turb_end=float(e[-1]))
    e_turb = e
    if rules:
        e = np.asarray(sr["E_nz"])[k]
        eref = e_turb_ref(t, e)
        info.update(e_nz_ref=eref, e_nz_end=float(e[-1]))
    if t_end >= DECAY_T_MIN - 1e-9:
        ok, slope, ratio = _decayed_cond(t, e, t_end, eref)
        w = t >= t_end - DECAY_WIN - 1e-9
        info.update(decay_slope=slope, decay_dbx_max=float(dbx[w].max()), decay_ratio=ratio)
        info["rule"] = "ratio"
        if ok and dbx[-1] < DBX_MAX:
            return "decayed", info
        if ok:                             # streamer at the current record: fossil hold
            k = t <= t_end - FOSSIL_HOLD + 1e-6
            th = float(t[k][-1]) if k.any() else None
            held = th is not None and _decayed_cond(t[k], e[k], th, eref)[0]
            info.update(fossil_hold=FOSSIL_HOLD, t_hold=th, hold_ok=bool(held))
            if held:
                return "decayed", info
    info.pop("rule", None)
    if rules:
        ends = np.arange(t_end, 0.0, -SEG)[::-1] if t_checks is None else [x for x in t_checks if x <= t_end + 1e-6]
        ends = [float(x) for x in ends]
        if not ends or abs(ends[-1] - t_end) > 1e-6:
            ends.append(t_end)
        dead, late = late_decay(sr, ends, rules)
        info["late"] = late
        if dead:
            info["rule"] = "late"
            if "hold" in late:
                info.update(fossil_hold=late["hold"], t_hold=late["t_hold"], hold_ok=True)
            return "decayed", info
    e = e_turb
    if decaying and t_end >= DECAYING_T_MIN - 1e-9:
        w = t >= max(t_end - DECAYING_WIN, T_REF) - 1e-9
        slope, sig = log_trend(t[w], e[w])
        info.update(trend_slope=slope, trend_sigma=sig, trend_dbx_max=float(dbx[w].max()),
                    trend_dbx_mean=float(dbx[w].mean()))
        if slope < 0 and -slope > DECAYING_NSIG * sig and -slope >= DECAYING_MIN_RATE and dbx[w].max() < DBX_MAX:
            info["rate"] = -slope
            return "decaying", info
    return None, info


def check_times(run):
    """End times (SEG_OK) of a chain's validated segments = the times of its decay checks."""
    return [float(open(os.path.join(run, x, "SEG_OK")).read().split()[0]) for x in seg_names(run)
            if os.path.exists(os.path.join(run, x, "SEG_OK"))]


def _snap(t, x):
    """the last record time at or before x (a check time from SEG_OK, e.g. 200.01 -> 200.0); x itself without one."""
    k = t <= x + 1e-6
    return float(t[k][-1]) if k.any() else float(x)


def first_decayed(sr, t_checks, rules):
    """(index, info) of the first check at which the "decayed" rules hold (recheck-decay), or (None, info of the last)."""
    t = np.asarray(sr["t"])
    ends, info = [_snap(t, x) for x in t_checks], {}
    for i, x in enumerate(ends):
        what, info = decay_verdict(sr, x, rules, ends[:i + 1], decaying=False)
        if what == "decayed":
            return i, info
    return None, info


def decay_verdict_checked(sr, t_checks, rules=None):
    """
    decay_verdict at the last check t_checks[-1] with persistence for "decaying": it is returned only if
    decay_verdict also gave "decaying" at the previous check t_checks[-2]; otherwise (None, info) with
    info["decaying_pending"] = True. info["decaying_prev"] = the previous check's verdict (when computed).
    Each check is evaluated at the last series record at or before its time (SEG_OK holds the solver's exact end
    time, e.g. 200.01, the records may sit at 200.0), so the current check equals decay_verdict(sr) at the last record.
    """
    t = np.asarray(sr["t"])
    ends = [_snap(t, x) for x in t_checks]
    what, info = decay_verdict(sr, ends[-1], rules, ends)
    if what == "decaying":
        tp = ends[-2] if len(ends) > 1 else None
        prev = decay_verdict(sr, tp, rules, ends[:-1])[0] if tp is not None else None
        info.update(decaying_prev=prev, t_prev_check=tp)
        if prev != "decaying":
            what = None
            info["decaying_pending"] = True
    return what, info


def check_decay(a):
    """
    after each segment (chain_run.sh, runs with "decay_check": true): exit 20 and write RUN/EARLY_STOP
    ("tEEEE decayed t=..." or "tEEEE decaying t=... rate=...") if a decay rule holds; exit 0 otherwise.
    Every check is appended to RUN/assess.log.
    """
    import datetime
    import sys
    run = os.path.abspath(a.run)
    cfg = json.load(open(os.path.join(run, "point.json")))
    sr = subcrit_series(run, cfg)
    forced = cfg["run_id"] in [x for x in os.environ.get("CAMPAIGN_TEST_FORCE_DECAY", "").split(",") if x]
    rules = (cfg.get("subcrit") or {}).get("decay")
    what, info = decay_verdict_checked(sr, check_times(run), rules)
    if forced:
        what = "decayed"
    done = [x for x in seg_names(run) if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    en = "E_nz" if rules else "E_turb"
    msg = (f"t={info['t_end']:g} {en}/{en}(t={T_REF:g}) {info.get('decay_ratio', np.nan):.3e} "
           f"slope200 {info.get('decay_slope', np.nan):.3e} max dBx {info.get('decay_dbx_max', np.nan):.3f}"
           + (f" slope500 {info['trend_slope']:.3e} +- {info['trend_sigma']:.3e}" if "trend_slope" in info else "")
           + (f" decayed condition holds but fossil hold not passed (streamer; not decayed at "
              f"t={info['t_hold']})" if info.get("fossil_hold") and not info.get("hold_ok") else "")
           + (f" decaying at this check only (previous check t={info['t_prev_check']}: "
              f"{info['decaying_prev'] or 'none'}): needs two consecutive" if info.get("decaying_pending") else "")
           + late_text(info))
    with open(os.path.join(run, "assess.log"), "a") as fh:
        fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} check-decay {what or 'none'} {msg}"
                 f"{' (TEST: forced)' if forced else ''}\n")
    if what is None:
        print(f"{cfg['run_id']}: no decay ({msg})")
        return
    reason = f"{done[-1]} {what} t={info['t_end']:g}" + (f" rate={info['rate']:.4e}" if "rate" in info and
                                                          not forced else "") + (hold_text(info) if not forced else "") \
        + (" rule=late" if info.get("rule") == "late" and not forced else "") + (" (TEST: forced)" if forced else "")
    with open(os.path.join(run, "EARLY_STOP.tmp"), "w") as fh:
        fh.write(reason + "\n")
    os.replace(os.path.join(run, "EARLY_STOP.tmp"), os.path.join(run, "EARLY_STOP"))
    print(f"{cfg['run_id']}: {reason} ({msg})")
    sys.exit(20)


def _three_phase(tb, y):
    """least squares of y(t) = y0 (t < ta), y0 - s1 (t - ta) (ta..tc), then - s2 (t - tc) more; grid search over the
    breaks ta >= tb[4], tc >= ta + 3 blocks (runs/review/pilot_1e4/decay.py). One break (constant, then collapse: tc = ta)
    is taken instead if the second does not pay (BIC): without a slow decline ta would be arbitrary. Returns (ta, tc) or
    None."""
    best = one = None
    for i in range(4, len(tb) - 6):
        for j in range(i + 3, len(tb) - 3):
            A = np.stack([np.ones_like(tb), -np.clip(tb - tb[i], 0, tb[j] - tb[i]), -np.clip(tb - tb[j], 0, None)], 1)
            p = np.linalg.lstsq(A, y, rcond=None)[0]
            x = float(np.sum((y - A @ p) ** 2))
            if best is None or x < best[0]:
                best = (x, float(tb[i]), float(tb[j]))
    if best is None:
        return None
    for c in np.arange(tb[4], tb[-3], (tb[1] - tb[0]) / 10):       # finer than the blocks: the collapse is steep
        A = np.stack([np.ones_like(tb), -np.clip(tb - c, 0, None)], 1)
        x = float(np.sum((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2))
        if one is None or x < one[0]:
            one = (x, float(c), float(c))
    n, tiny = len(tb), 1e-12 * float(np.sum((y - y.mean()) ** 2)) + 1e-300
    return (one if n * np.log((one[0] + tiny) / (best[0] + tiny)) < 2 * np.log(n) else best)[1:]


def transient(sr, t_decay, R=None):
    """
    the plateau a decayed run left, for outcome.transient: fit of a constant, slow decline and collapse (_three_phase) to ln of
    the TRANSIENT_BLOCK means of Q/Q_MHD from t_min = 500 to the first block below q_frac x the largest block (at most
    to t_decay); the plateau is the first phase, [t_min, decline_from]. Returns dict(level = round(<max_y dBx>), dbx_max
    = [mean, error], Q_over_QMHD = [mean, error] (zr.mean_and_error, 0.1 grid), window, decline_from, collapse_from,
    definition); level None and a reason if the run died too early for a fit.
    """
    import two_state as ts
    import zpinch_runtools as zr
    R = R or DECAY_RULES
    t0, q, b, w0 = np.asarray(sr["t0d"]), np.asarray(sr["q"]), TRANSIENT_BLOCK, R["t_min"]
    out = dict(level=None, definition=f"first phase of a three-phase (or, by BIC, two-phase) fit of ln({b:g}-R/vA means of Q/Q_MHD) from t = {w0:g} to "
                                      f"the first block below {R['q_frac']:g} x the largest")
    e = np.arange(w0, t_decay + 1e-6, b)
    if len(e) < 2:
        return dict(out, reason=f"decayed before {w0 + b:g}")
    i = np.searchsorted(t0, e)
    qb = np.array([q[x:y].mean() if y > x else np.nan for x, y in zip(i[:-1], i[1:])])
    tb = 0.5 * (e[:-1] + e[1:])
    low = np.flatnonzero(~(qb >= R["q_frac"] * np.nanmax(qb)) | ~(qb > 0))
    n = int(low[0]) if low.size else len(qb)
    f = _three_phase(tb[:n], np.log(qb[:n])) if n >= 11 else None
    if f is None:
        return dict(out, reason=f"only {n} blocks before the collapse: no plateau fitted")
    tg = np.arange(w0, f[0] + 1e-9, ts.DT)
    mq, eq, _, _ = zr.mean_and_error(np.interp(tg, t0, q))
    md, ed, _, _ = zr.mean_and_error(np.interp(tg, sr["t"], sr["dbx"]))
    return dict(out, level=int(round(md)), dbx_max=[md, ed], Q_over_QMHD=[mq, eq], window=[float(w0), f[0]],
                decline_from=f[0], collapse_from=f[1])


def outcome(run, cfg, verdict, t_s=None, extra=None, decay=None, sr=None):
    """
    the "outcome" entry of point.json at FINAL (runs with an "ic" entry only): verdict, t_decay (+ rate),
    <Q/Q_MHD> +- error and <max_y dBx> +- error (zpinch_runtools.mean_and_error on the 0.1 grid), n =
    round(<max_y dBx>), fraction of time with |max_y dBx - n| < STREAMER_TOL, statistics window ([t_s, t_end] for
    saturated / cap; the last DECAYING_WIN, from T_REF at the earliest, for decayed / decaying), trend500 = (slope,
    sigma) of ln E_turb (log_trend: block bootstrap) and mean / max of max_y dBx over [max(t_end - DECAYING_WIN,
    T_REF), t_end] (used by line-advance for a "not saturated (cap)" member), e_turb0 = E_turb(0), e_turb_ref =
    E_turb(T_REF) (the decay rules' reference), t_ref = T_REF, dbx_end = max_y dBx at the last record and
    fossil_streamer = (verdict "decayed" and dbx_end >= DBX_MAX: a frozen mean-line streamer left by dead turbulence);
    for "decayed": fossil_hold = {hold FOSSIL_HOLD, applied (the hold was required: streamer at the decay check),
    t_also_decayed (the earlier record where the decayed condition also held)}; streamer_trend (no rule uses it) =
    slope and block-bootstrap sigma (log_trend) of ln |dBx_ky1|^2 (line_y coefficient) and its mean, over the
    statistics window ("stat") and over [max(t_end - DECAYING_WIN, T_REF), t_end] ("last").
    Verdict "decayed" (2026-12-18): n = None (no level: not a point with n = 0) and no frac_near_n; Q_over_QMHD and dbx_max are
    those of the dead end state (last DECAYING_WIN); transient = the plateau it left (transient()); decay_rule ("ratio" |
    "late"), decay_rules (the values used). decay = dict(t, info, rules, version): the decay found by recheck-decay,
    instead of the EARLY_STOP file. sr: subcrit_series of the run, if already read.
    """
    _imports()
    import two_state as ts
    import zpinch_runtools as zr
    sr = subcrit_series(run, cfg) if sr is None else sr
    t_end = float(sr["t"][-1])
    out = dict(verdict=verdict, t_end=t_end, e_turb0=sr["e_turb0"], t_ref=T_REF, e_turb_ref=sr["e_turb_ref"],
               e_turb_end=float(sr["E_turb"][-1]), dbx_end=float(sr["dbx"][-1]))
    out["fossil_streamer"] = bool(verdict == "decayed" and out["dbx_end"] >= DBX_MAX)
    if verdict in ("decayed", "decaying"):
        es = open(os.path.join(run, "EARLY_STOP")).read() if os.path.exists(os.path.join(run, "EARLY_STOP")) else ""
        if decay:
            es = f"decayed t={decay['t']:.10g}" + hold_text(decay["info"]) + f" rule={decay['info']['rule']}"
        tok = dict(x.split("=", 1) for x in es.split() if "=" in x)
        out["t_decay"] = float(tok["t"]) if "t" in tok else t_end
        if "rate" in tok:
            out["rate"] = float(tok["rate"])
        if verdict == "decayed":
            out["fossil_hold"] = dict(hold=FOSSIL_HOLD, applied="fossil_hold" in tok,
                                      t_also_decayed=float(tok["also_decayed_at"]) if "also_decayed_at" in tok else None)
            sub = cfg.get("subcrit") or {}
            rules, ver = (decay["rules"], decay["version"]) if decay else (sub.get("decay"), sub.get("rules"))
            out["decay_rule"] = tok.get("rule", "ratio")
            out["decay_rules"] = dict(rules, version=ver) if rules else None
            out["transient"] = transient(sr, out["t_decay"], rules)
        w0 = max(min(T_REF, t_end), t_end - DECAYING_WIN)
    else:
        w0 = t_s if t_s is not None else max(cfg.get("subcrit", {}).get("t_stat_min", 0.0), t_end - DECAYING_WIN)
    tg = np.arange(w0, t_end + 1e-9, ts.DT)
    out["window"] = [float(w0), t_end]
    if len(tg) > 20:
        mq, eq, _, _ = zr.mean_and_error(np.interp(tg, sr["t0d"], sr["q"]))
        dg = np.interp(tg, sr["t"], sr["dbx"])
        md, ed, _, _ = zr.mean_and_error(dg)
        n = int(round(md))
        out.update(Q_over_QMHD=[mq, eq], dbx_max=[md, ed], n=n,
                   frac_near_n=float(np.mean(np.abs(dg - n) < STREAMER_TOL)))
    if verdict == "decayed":
        out["n"] = None
        out.pop("frac_near_n", None)
    w = sr["t"] >= max(min(T_REF, t_end), t_end - DECAYING_WIN) - 1e-9
    slope, sig = log_trend(sr["t"][w], sr["E_turb"][w])
    out["trend500"] = dict(slope=slope, sigma=sig, dbx_mean=float(sr["dbx"][w].mean()),
                           dbx_max=float(sr["dbx"][w].max()))

    def _st(m):
        sl, sg = log_trend(sr["t"][m], sr["dbx1sq"][m])
        return dict(window=[float(sr["t"][m][0]), t_end], slope=sl, sigma=sg, mean=float(sr["dbx1sq"][m].mean()))
    out["streamer_trend"] = dict(stat=_st(sr["t"] >= w0 - 1e-9), last=_st(w),
                                 definition="slope (per R/vA) and block-bootstrap sigma of ln |dBx_ky1|^2 and its mean "
                                            "(|ky Psi_ky1|^2, line_y coefficient; real-space amplitude 2 |.|)")
    if extra:
        out.update(extra)
    return out


def assess(a):
    """extension-rule verdict for a chain (CPU, from output.0d.nc)."""
    import sys
    sys.path.insert(0, os.path.expanduser("~/flucs_work/reference/curvy3d"))
    sys.path.insert(0, os.path.expanduser("~/flucs_work/runs/tools"))
    sys.path.insert(0, os.path.expanduser("~/flucs_work/flucs/src"))
    import two_state as ts
    import zpinch_runtools as zr
    from f_analyse import t_saturation
    from flucs.systems.zpinch_fourier.zpinch_readers import load_diag
    run = os.path.abspath(a.run)
    cfg = json.load(open(os.path.join(run, "point.json")))
    segs = seg_names(run)
    done = [x for x in segs if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    sub = cfg.get("subcrit")              # subcritical mode: its own constants (prod4: the module constants)
    T_STAT, T_STAT_MAX, EXT = (sub["t_stat"], sub["t_stat_max"], sub["ext"]) if sub and not sub.get("rules") else \
        (globals()["T_STAT"], globals()["T_STAT_MAX"], globals()["EXT"])
    has_ic = "ic" in cfg
    if os.path.exists(os.path.join(run, "EARLY_STOP")):
        es = open(os.path.join(run, "EARLY_STOP")).read().strip()
        if not has_ic:
            return _verdict(a, run, cfg, "FINAL", None, f"{cfg['run_id']}: EARLY_STOP ({es}) -> FINAL")
        verdict = "decayed" if " decayed " in f" {es} " else "decaying" if " decaying " in f" {es} " else "runaway"
        return _verdict(a, run, cfg, "FINAL", None, f"{cfg['run_id']}: EARLY_STOP ({es}) -> FINAL (outcome {verdict})",
                        outcome(run, cfg, verdict))
    if len(done) < len(segs):
        print(f"{cfg['run_id']}: {len(done)}/{len(segs)} segments done -> resubmit (not finished)")
        if getattr(a, "apply", False):
            raise SystemExit(2)
        return
    t, d = load_diag([os.path.join(run, x, "output.0d.nc") for x in done], "energy", ["Q_over_QMHD"])
    o = np.argsort(t, kind="stable")
    t, q = t[o], d["Q_over_QMHD"][o]
    t_sat = t_saturation(t, q)
    t_end = float(t[-1])
    t_min = sub["t_stat_min"] if sub else 0.0
    if sub:                                # a decay trend is never extended: FINAL with outcome decayed / decaying
        what, dinfo = decay_verdict_checked(subcrit_series(run, cfg), check_times(run), sub.get("decay"))
        if what:
            reason = f"{done[-1]} {what} t={dinfo['t_end']:g}" + (f" rate={dinfo['rate']:.4e}" if "rate" in dinfo
                                                                   else "") + hold_text(dinfo) \
                + (" rule=late" if dinfo.get("rule") == "late" else "")
            if getattr(a, "apply", False):
                with open(os.path.join(run, "EARLY_STOP.tmp"), "w") as fh:
                    fh.write(reason + " (assess)\n")
                os.replace(os.path.join(run, "EARLY_STOP.tmp"), os.path.join(run, "EARLY_STOP"))
            return _verdict(a, run, cfg, "FINAL", None, f"{cfg['run_id']}: {reason} -> FINAL (outcome {what})",
                            outcome(run, cfg, what) if has_ic and getattr(a, "apply", False) else None)
        if sub.get("rules"):               # rules "stationarity-N": window, verdict and extensions
            return _assess_stationarity(a, run, cfg, sub, done, has_ic)
    t_cap_unsat = t_min + T_STAT_MAX if sub else T_STAT_MAX
    if not np.isfinite(t_sat):
        if t_end >= t_cap_unsat - 1e-6:
            return _verdict(a, run, cfg, "FINAL", None, f"{cfg['run_id']}: not saturated by t = {t_end:.0f}; FINAL (cap)",
                            outcome(run, cfg, "not saturated (cap)") if has_ic else None)
        new_end = float(np.ceil(min(t_end + EXT, t_cap_unsat) / cfg["seg"] - 1e-9) * cfg["seg"])
        return _verdict(a, run, cfg, "EXTEND", new_end, f"{cfg['run_id']}: not saturated by t = {t_end:.0f}; "
                        f"EXTEND to {new_end:g}")
    t_s = float(np.ceil((t_sat + T0_OFFSET) / 10.0) * 10.0)
    if sub:
        t_s = max(t_s, t_min)              # a kick's / continuation's initial transient is never statistics
    tg = np.arange(t_s, t_end + 1e-9, ts.DT)
    qg = np.interp(tg, t, q)
    reasons = []
    if t_end - t_s < T_STAT - 1e-6:
        reasons.append(f"T_stat {t_end - t_s:.0f} < {T_STAT:g}")
    if len(tg) > 20:
        m, e, _, _ = zr.mean_and_error(qg)
        if e / m > 0.10:
            reasons.append(f"rel. error {e / m:.2f} > 0.10")
        z, rd = zr.drift_z(qg)          # (z, relative change of the half means): zpinch_runtools convention
        if np.isfinite(z) and abs(z) > 3 and abs(rd) > 0.10:
            reasons.append(f"drift z {z:.1f}, {rd:.0%}")
        lab, eps = ts.classify(tg, qg, ts.QH, ts.QL)
        sw = sum(1 for x, y in zip(eps[:-1], eps[1:]) if x[0] != y[0])
        if (lab == 1).any() and (lab == -1).any() and sw < 10:
            reasons.append(f"two-state, {sw} switches < 10")
        info = f"<Q/Q_MHD> {m:.3f} +- {e:.3f}, switches {sw}"
    else:
        info = "too short for statistics"
    cap = t_s + T_STAT_MAX
    if reasons and t_end < cap - 1e-6:
        target = t_s + T_STAT if t_end - t_s < T_STAT else t_end + EXT
        new_end = float(np.ceil(min(target, cap) / cfg["seg"] - 1e-9) * cfg["seg"])
        return _verdict(a, run, cfg, "EXTEND", new_end, f"{cfg['run_id']}: t_sat {t_sat:.1f}, stats from {t_s:g} to "
                        f"{t_end:.0f}; {info}; EXTEND to {new_end:g} ({'; '.join(reasons)})")
    oc = outcome(run, cfg, "not saturated (cap)" if reasons else "saturated", t_s,
                 dict(open_reasons=reasons, t_sat=t_sat)) if has_ic else None
    return _verdict(a, run, cfg, "FINAL", None, f"{cfg['run_id']}: t_sat {t_sat:.1f}, stats from {t_s:g} to {t_end:.0f}; "
                    f"{info}; FINAL" + (f" (cap t_s + {T_STAT_MAX:g} reached; open: {'; '.join(reasons)})" if reasons else "")
                    + (f" (outcome {oc['verdict']})" if oc else ""), oc)


def _decayed_text(rid, oc):
    tr = oc.get("transient") or {}
    return (f"{rid}: decayed at t = {oc['t_decay']:g} (rule {oc['decay_rule']}), n none, Q/Q_MHD {oc['Q_over_QMHD'][0]:.1e}; "
            + (f"transient plateau: level {tr['level']}, <max_y dBx> {tr['dbx_max'][0]:.2f} +- {tr['dbx_max'][1]:.2f}, Q/Q_MHD "
               f"{tr['Q_over_QMHD'][0]:.3f} +- {tr['Q_over_QMHD'][1]:.3f}, t = {tr['window'][0]:g}-{tr['window'][1]:g}"
               if tr.get("level") is not None else f"no transient plateau ({tr.get('reason')})"))


def recheck_decay(a):
    """
    campaign.py recheck-decay RUN [RUN ...] [--apply]: today's "decayed" rules (DECAY_RULES) on FINAL subcritical runs, at
    every check they had (end of each validated segment). If a rule holds at some check, the outcome is rewritten as
    that of a decayed run (outcome(): t_decay = the first such check, n none, transient plateau); the old outcome and FINAL
    text go into point.json history (action "recheck-decay", date, old and new rules version), FINAL gets the new text (the
    old file is kept as FINAL.recheck-<time>), assess.log a line. No data are touched, and the run's frozen statistics rules stay.
    Dry run unless --apply. All runs are checked before any is changed; refused: not subcritical, not FINAL, claimed by a
    worker, EARLY_STOP (its outcome was decided by a rule while it ran). Already "decayed": nothing to do.
    """
    import datetime
    runs = list(dict.fromkeys(os.path.abspath(r) for r in [a.run, a.line, *a.more] if r))
    tag, todo = "" if a.apply else "DRY RUN: ", []
    for run in runs:
        cfg = json.load(open(os.path.join(run, "point.json")))
        rid, oc = cfg["run_id"], cfg.get("outcome") or {}
        if cfg.get("mode") != "subcrit":
            raise SystemExit(f"{rid}: recheck-decay is for subcritical runs only; nothing changed")
        if not os.path.exists(os.path.join(run, "FINAL")) or not oc or "claimed" in _queue_entries(os.path.dirname(run), rid):
            raise SystemExit(f"{rid}: not FINAL with an outcome (or claimed by a worker): nothing changed")
        if oc["verdict"] == "decayed":
            print(f"{tag}{rid}: outcome already 'decayed' (t_decay {oc.get('t_decay'):g}): nothing to do")
            continue
        if os.path.exists(os.path.join(run, "EARLY_STOP")):
            raise SystemExit(f"{rid}: EARLY_STOP present (outcome '{oc['verdict']}'): nothing changed")
        sr = subcrit_series(run, cfg)
        i, info = first_decayed(sr, check_times(run), DECAY_RULES)
        if i is None:
            print(f"{tag}{rid}: not decayed at any of its {len(check_times(run))} checks (outcome '{oc['verdict']}' kept; last check:"
                  f"{late_text(info)})")
            continue
        new = outcome(run, cfg, "decayed", decay=dict(t=info["t_end"], info=info, rules=DECAY_RULES, version=SUBCRIT_RULES),
                      sr=sr)
        print(f"{tag}{_decayed_text(rid, new)}\n   check:{late_text(info) or ' ratio rule'}; old outcome '{oc['verdict']}' (n "
              f"{oc.get('n')}) -> point.json history")
        if cfg.get("line"):
            print(f"   note: member of line {cfg['line']}: the line file is not changed")
        todo.append((run, cfg, new))
    if not a.apply:
        return
    for run, cfg, new in todo:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        fin = os.path.join(run, "FINAL")
        old = open(fin).read().strip()
        cfg2 = dict(cfg, outcome=new)
        cfg2["history"] = (cfg.get("history") or []) + [dict(
            action="recheck-decay", date=now, rules_from=(cfg.get("subcrit") or {}).get("rules"), rules_to=SUBCRIT_RULES,
            decay_rules=dict(DECAY_RULES), t_decay=new["t_decay"], outcome=cfg["outcome"], final=old)]
        shutil.copyfile(fin, os.path.join(run, f"FINAL.recheck-{now.replace(':', '')}"))
        write_point(run, cfg2)
        msg = f"{_decayed_text(cfg['run_id'], new)}; FINAL (outcome decayed; recheck-decay {now} under {SUBCRIT_RULES})"
        with open(fin + ".tmp", "w") as fh:
            fh.write(msg + "\n")
        os.replace(fin + ".tmp", fin)
        with open(os.path.join(run, "assess.log"), "a") as fh:
            fh.write(f"{now} {msg}\n")
        print(f"applied: {cfg['run_id']}")


def stationarity_summary(res):
    """the outcome.stationarity entry: assess_subcrit's result (JSON-safe) + the one-line verdict."""
    st = _stationarity()
    return dict(st.jsonable(res), why=st.why(res))


def _assess_stationarity(a, run, cfg, sub, done, has_ic):
    """
    subcritical rules "stationarity-N" (after the decay check, which is unchanged), with the run's own frozen values
    (point.json subcrit.params): end < t_init -> EXTEND to t_init (or to the cap if that is lower);
    stationarity.assess_subcrit settled -> FINAL "saturated" (statistics window = its window); not settled -> EXTEND
    by ext (in whole segments) up to cap; at the cap -> FINAL "not settled (cap)" with the failing tests
    (outcome.open_reasons). "end" = the nominal end of the last segment (all are validated here), never the time of the
    last record, so a run at its cap is always FINAL with an outcome and never extended. The outcome carries the whole
    assessment (outcome.stationarity).
    """
    st = _stationarity()
    sr = subcrit_series(run, cfg)
    t_end = float(min(sr["t0d"][-1], sr["t"][-1]))
    t_nom = float(int(done[-1][1:]))                       # nominal end of the last segment (its name)
    seg = cfg["seg"]
    rid = cfg["run_id"]
    t_first = min(sub["t_init"], sub["cap"])
    if t_nom < t_first - 1e-6:
        new_end = float(np.ceil(t_first / seg - 1e-9) * seg)
        return _verdict(a, run, cfg, "EXTEND", new_end, f"{rid}: t_end {t_end:.0f} < {t_first:g} "
                        f"(rules {sub['rules']}); EXTEND to {new_end:g}")
    res = st.assess_subcrit(sr, sub["t_stat_min"], sub.get("params"), sub["rules"])
    w0, w1 = res["window"]
    T = res["tests"]
    info = (f"window [{w0:.0f}, {w1:.0f}] ({w1 - w0:.0f}; MSER Q {res['mser']['Q'][0]:.0f} dBx {res['mser']['dbx'][0]:.0f} "
            f"ln|c1|^2 {res['mser']['ln_c1sq'][0]:.0f}), tau_int {T['memory']['tau']:.0f} (x{T['memory']['n_tau']:.1f}), "
            f"drift z Q {T['drift_Q']['z']:.1f} dBx {T['drift_dbx']['z']:.1f}, switches {T['switches']['switches']}: "
            f"{st.why(res)}")
    if res["settled"]:
        oc = outcome(run, cfg, "saturated", w0, dict(stationarity=stationarity_summary(res))) if has_ic else None
        return _verdict(a, run, cfg, "FINAL", None, f"{rid}: {info}; FINAL (outcome saturated)", oc)
    if t_nom < sub["cap"] - 1e-6:
        new_end = float(np.ceil(min(t_nom + sub["ext"], sub["cap"]) / seg - 1e-9) * seg)
        return _verdict(a, run, cfg, "EXTEND", new_end, f"{rid}: {info}; EXTEND to {new_end:g}")
    oc = outcome(run, cfg, "not settled (cap)", w0, dict(stationarity=stationarity_summary(res),
                                                         open_reasons=res["failing"])) if has_ic else None
    return _verdict(a, run, cfg, "FINAL", None, f"{rid}: {info}; FINAL (cap {sub['cap']:g} reached; outcome not "
                    f"settled (cap))", oc)


def _verdict(a, run, cfg, what, new_end, msg, oc=None):
    """print the verdict; with --apply (used by chain_run.sh on the node): EXTEND -> add the segments up to new_end
    and exit 10; FINAL -> write RUN/FINAL and exit 0. Every verdict is appended to RUN/assess.log."""
    import datetime
    import sys
    print(msg)
    with open(os.path.join(run, "assess.log"), "a") as fh:
        fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")
    if not getattr(a, "apply", False):
        if what == "EXTEND":
            print(f"   -> python campaign.py extend {run} --t-end {new_end:g}")
        return
    if what == "EXTEND":
        new = add_segments(run, cfg, new_end)
        if new:
            print(f"   applied: added {len(new)} segments {new[0]}..{new[-1]}")
            sys.exit(10)
        msg += " -- no segment added (target not beyond the last segment): FINAL"
        print(msg)
    if oc is not None:
        write_point(run, dict(cfg, outcome=oc))
    with open(os.path.join(run, "FINAL.tmp"), "w") as fh:
        fh.write(msg + "\n")
    os.replace(os.path.join(run, "FINAL.tmp"), os.path.join(run, "FINAL"))


def _queue_entries(root, rid):
    """{state: [entry names]} of RUN's entries in ROOT/queue (todo/T*, claimed, done, failed)."""
    q = os.path.join(root, "queue")
    out = {}
    for d in ("todo/T1", "todo/T2", "todo/T3", "claimed", "done", "failed"):
        p = os.path.join(q, d)
        if os.path.isdir(p):
            es = [e for e in os.listdir(p) if not e.endswith(".owner") and "_" in e and e.split("_", 1)[1] == rid]
            if es:
                out[d] = sorted(es)
    return out


class Refused(Exception):
    """reopen: this run (or the disk check) is refused; nothing has been changed."""


def _last_nominal(names):
    return float(int(names[-1][1:])) if names else 0.0


def disk_growth(run, cfg, t_target, nseg=5):
    """(bytes, bytes per 100 R/vA, source) RUN will still write up to t_target: the output files (everything but the 3D
    states) of its last nseg validated segments, the larger of size on disk and apparent size; DISK_MB100 without one."""
    done = [x for x in seg_names(run) if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    per, src = DISK_MB100.get(cfg.get("tier"), max(DISK_MB100.values())) * 1e6, "table"
    if done:
        use = app = 0
        for x in done[-nseg:]:
            for f in os.listdir(os.path.join(run, x)):
                if not f.startswith(("state", "restart")):
                    st = os.stat(os.path.join(run, x, f))
                    use, app = use + st.st_blocks * 512, app + st.st_size
        per, src = max(use, app) / len(done[-nseg:]) / cfg["seg"] * 100.0, "measured"
    return max(0.0, t_target - _last_nominal(done)) / 100.0 * per, per, src


def queued_growth(root, skip):
    """[(run_id, bytes)] still to be written by the runs in todo/ or claimed/ of ROOT/queue and of the queues of the
    campaign folders next to ROOT, up to their cap (subcrit.cap; older rules: the latest end they allow), without the
    run folders in skip."""
    out, seen = [], {os.path.realpath(x) for x in skip}
    up = os.path.dirname(root)
    for r in sorted({root} | {os.path.join(up, d) for d in os.listdir(up)
                              if os.path.isdir(os.path.join(up, d, "queue"))}):
        for d in ("todo/T1", "todo/T2", "todo/T3", "claimed"):
            p = os.path.join(r, "queue", d)
            for e in sorted(os.listdir(p)) if os.path.isdir(p) else []:
                if e.endswith(".owner") or "_" not in e:
                    continue
                run = os.path.join(r, e.split("_", 1)[1])
                if os.path.realpath(run) in seen:
                    continue
                seen.add(os.path.realpath(run))
                try:
                    cfg = json.load(open(os.path.join(run, "point.json")))
                    sub = cfg.get("subcrit") or {}
                    last = _last_nominal(seg_names(run))
                    cap = sub["cap"] if "cap" in sub else sub["t_stat_min"] + sub["t_stat_max"] if "t_stat_max" in sub \
                        else last + T_STAT_MAX
                    out.append((cfg["run_id"], disk_growth(run, cfg, max(cap, last))[0]))
                except (OSError, ValueError, KeyError) as x:
                    raise Refused(f"disk check: cannot project the queued run {run} ({type(x).__name__}: {x})")
    return out


def home_usage():
    """bytes used by the home folder: one `du -s -k ~` (no shell; DISK_DU_TIMEOUT s). Refused if it fails or times out.
    Tests: CAMPAIGN_TEST_DU = another command (called with the folder as last argument)."""
    import shlex
    import subprocess
    home = os.path.expanduser("~")
    cmd = shlex.split(os.environ.get("CAMPAIGN_TEST_DU", "du -s -k")) + [home]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=DISK_DU_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise Refused(f"disk check: '{' '.join(cmd)}' took more than {DISK_DU_TIMEOUT:g} s: usage unknown (a longer limit: "
                      "DISK_DU_TIMEOUT=<s> in the environment)")
    except OSError as x:
        raise Refused(f"disk check: '{' '.join(cmd)}' failed ({x}): usage unknown")
    w = p.stdout.split()
    if p.returncode != 0 or not w or not w[0].isdigit():
        raise Refused(f"disk check: '{' '.join(cmd)}' failed (exit {p.returncode}; {p.stderr.strip()[-200:]}): usage unknown")
    return float(w[0]) * 1024.0


def disk_check(root, items):
    """
    items = [(run, cfg, cap)] about to be reopened. Projects the disk use once all of them and all queued runs have
    written everything up to their caps, prints it, and raises Refused if less than DISK_RESERVE_GB of DISK_QUOTA_GB
    would be left or the usage cannot be measured. The caps bound every automatic extension, so this one check is enough.
    """
    G = 2.0 ** 30
    g = [(cfg["run_id"], cap) + disk_growth(run, cfg, cap) for run, cfg, cap in items]
    for rid, cap, b, per, src in g:
        print(f"   disk: {rid} to its cap {cap:g}: +{b / G:.2f} GB ({per / 1e6:.1f} MB per 100 R/vA, {src})")
    new = sum(x[2] for x in g) / G
    qg = queued_growth(root, [run for run, _, _ in items])
    que = sum(b for _, b in qg) / G
    print(f"   disk: measuring the home folder with du (limit {DISK_DU_TIMEOUT:g} s) ...", flush=True)
    used = home_usage() / G
    left = DISK_QUOTA_GB - used - new - que
    txt = (f"used {used:.1f} + these {len(g)} run(s) to their cap {new:.1f} + {len(qg)} already queued {que:.1f} = "
           f"{used + new + que:.1f} of {DISK_QUOTA_GB:g} GB (GB = GiB, as du -h); left {left:.2f}, reserve {DISK_RESERVE_GB:g}")
    if left < DISK_RESERVE_GB:
        raise Refused(f"disk check: {txt}: does not fit (lower --cap, free space, or --force)")
    print(f"   disk: {txt}: fits")


def _reopen_plan(run, a, k):
    """what reopen would do with RUN (read-only): dict(kind "none" | "complete" | "reopen", msg, cap, ...); raises
    Refused. k = position in the command (--queue-rank + k)."""
    root = os.path.dirname(run)
    cfg = json.load(open(os.path.join(run, "point.json")))
    rid = cfg["run_id"]
    if cfg.get("mode") != "subcrit":
        raise Refused(f"{rid}: reopen is for subcritical runs only (point.json mode {cfg.get('mode')!r})")
    q = _queue_entries(root, rid)
    if "claimed" in q:
        raise Refused(f"{rid}: claimed by a worker ({q['claimed']}): running, not reopened")
    segs = seg_names(run)
    done = [x for x in segs if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    final = os.path.exists(os.path.join(run, "FINAL"))
    es_path = os.path.join(run, "EARLY_STOP")
    es = open(es_path).read().strip() if os.path.exists(es_path) else None
    hist = cfg.get("history") or []
    last = hist[-1] if hist and hist[-1].get("action") == "reopen" else None
    if last is not None and last.get("rules_to") != SUBCRIT_RULES:
        last = None
    oc = cfg.get("outcome") or {}
    sub0 = cfg.get("subcrit") or {}
    cap0 = sub0.get("cap")
    cap = float(a.cap if a.cap is not None else SUBCRIT_STAT["cap"])
    base = dict(run=run, root=root, cfg=cfg, rid=rid)
    if a.t_end in (None, "auto"):
        if final and oc.get("verdict") == "saturated" and (oc.get("stationarity") or {}).get("rules_version") == SUBCRIT_RULES:
            return dict(base, kind="none", msg=f"{rid}: settled under {SUBCRIT_RULES}: nothing to do (give --t-end to continue "
                        "it anyway)")
        # one extension step, as assess would have made below a higher cap; never below t_init
        T = last["t_end_target"] if last is not None and not final else \
            min(max(SUBCRIT_STAT["t_init"], _last_nominal(done) + SUBCRIT_STAT["ext"]), cap)
    else:
        T = float(a.t_end)
    cut = last is not None and final and "outcome" not in cfg      # a reopen interrupted before it removed FINAL
    if last is not None and last.get("t_end_target", 0) >= T - 1e-9:
        when = f"reopened to {last['t_end_target']:g} (cap {cap0:g}) under {SUBCRIT_RULES} on {last['date']}"
        if not final or cut:                 # queued or stopped between two steps: complete it; an explicit --cap applies
            missing = add_segments_plan(run, cfg, T)
            newcap = cap if a.cap is not None and abs(cap - cap0) > 1e-9 else None
            t_last = _last_nominal(segs + missing)
            if newcap is not None and newcap < t_last - 1e-9:
                raise Refused(f"{rid}: --cap {newcap:g} is below its planned end {t_last:g}: not changed")
            todo = any(x.startswith("todo") for x in q)
            acts = (["remove the old FINAL (interrupted reopen)"] if cut else []) + \
                ([f"add segments {missing[0]}..{missing[-1]}"] if missing else []) + ([] if todo else ["enqueue"]) + \
                ([f"cap {cap0:g} -> {newcap:g}"] if newcap is not None else [])
            if not acts:
                return dict(base, kind="none", msg=f"{rid}: already {when}: nothing to do")
            return dict(base, kind="complete", msg=f"{rid}: already {when}; completing: {', '.join(acts)}", T=T,
                        missing=missing, newcap=newcap, cap=newcap or cap0, todo=todo, rank=last.get("rank", 10),
                        es=es if cut else None, qold=[(d, e) for d in ("done", "failed") for e in q.get(d, [])] if cut else [])
        if not (a.cap is not None and cap > cap0 + 1e-9 and oc.get("verdict") == "not settled (cap)"):
            return dict(base, kind="none", msg=f"{rid}: {when} and FINAL since: nothing to do (a larger --t-end, or for "
                        "'not settled (cap)' a larger --cap, reopens it again)")
    if not final:
        raise Refused(f"{rid}: no FINAL (running or unfinished): not reopened (extend / resubmit instead)")
    if es is not None and not a.force:
        kind = "decay" if (" decayed " in f" {es} " or " decaying " in f" {es} ") else "runaway / other"
        raise Refused(f"{rid}: EARLY_STOP ({es}; {kind}): not reopened (use --force to reopen anyway)")
    if es is None and oc.get("verdict") in ("decayed", "decaying") and not a.force:       # relabelled by recheck-decay
        raise Refused(f"{rid}: outcome '{oc['verdict']}' (t_decay {oc.get('t_decay')}): not reopened (use --force to reopen anyway)")
    if not done:
        raise Refused(f"{rid}: no validated segment: not reopened")
    tail = segs[segs.index(done[-1]) + 1:]          # after the last validated segment: only never-started ones allowed
    bad = [x for x in segs[:segs.index(done[-1])] if x not in done] + \
          [x for x in tail if set(os.listdir(os.path.join(run, x))) - {"input.toml"}]
    if bad:
        raise Refused(f"{rid}: segment(s) {bad} not validated but started (or before a validated one): not reopened")
    new = add_segments_plan(run, cfg, T)
    t_new = _last_nominal(segs + new)
    if cap < t_new - 1e-9:
        raise Refused(f"{rid}: cap {cap:g} is below the run's new t_end {t_new:g}: not reopened (--cap C >= t_end)")
    _, t_state = final_state(run)
    qold = [(d, e) for d in ("done", "failed") for e in q.get(d, [])]
    rank = int(qold[0][1].split("_", 1)[0]) if qold else (0 if cfg.get("line") else 10)
    if a.queue_rank is not None:                    # claim order of the todo entry (e.g. longest run first)
        rank = int(a.queue_rank) + k
    sub = subcrit_rules(sub0.get("t_stat_min", T_STAT_MIN.get((cfg.get("ic") or {}).get("type"), 300.0)), cap)
    entry = dict(action="reopen", date=None, rules_from=sub0.get("rules", "subcrit-tools 2026-12-08 "
                 "(t_stat 1000, t_stat_max 4000, ext 500, half-median t_sat)"), rules_to=SUBCRIT_RULES,
                 t_end_before=_last_nominal(done), t_state=t_state, t_end_target=T, cap_before=cap0, cap=cap, rank=rank,
                 subcrit_before=cfg.get("subcrit"), outcome=cfg.get("outcome"),
                 final=open(os.path.join(run, "FINAL")).read().strip(), early_stop=es,
                 queue_archived=[f"{d}/{e}" for d, e in qold], forced=bool(es is not None or oc.get("verdict") in ("decayed", "decaying")))
    msg = (f"{rid}: reopen from {done[-1]} (state t = {t_state:.4f}) to t_end {T:g}, cap {cap:g}, under {SUBCRIT_RULES}: "
           + (f"add {len(new)} segments {new[0]}..{new[-1]}" if new else "no segment added (T <= current end: the "
              "chain's assess decides at once)")
           + f"; outcome '{oc.get('verdict')}' and FINAL -> point.json history"
           + (f"; EARLY_STOP ({es}) removed (--force)" if es else "")
           + (f"; queue {', '.join(entry['queue_archived'])} -> queue/history/" if qold else "")
           + f"; enqueue todo/{cfg['tier']}/{rank:02d}_{rid}")
    return dict(base, kind="reopen", msg=msg, T=T, cap=cap, sub=sub, entry=entry, es=es, qold=qold, rank=rank,
                last_done=done[-1], hist=hist)


def _reopen_retire(p, now):
    """FINAL (and a forced run's EARLY_STOP) -> *.reopened-<now>; the done/failed queue entries -> queue/history/."""
    run, hq = p["run"], os.path.join(p["root"], "queue", "history")
    for f in ("FINAL",) + (("EARLY_STOP",) if p["es"] is not None else ()):
        if os.path.exists(os.path.join(run, f)):
            os.replace(os.path.join(run, f), os.path.join(run, f"{f}.reopened-{now.replace(':', '')}"))
    os.makedirs(hq, exist_ok=True)
    for d, e in p["qold"]:
        for x in (e, e + ".owner"):
            src = os.path.join(p["root"], "queue", d, x)
            if os.path.exists(src):
                os.replace(src, os.path.join(hq, f"{x}.{now.replace(':', '')}"))


def _reopen_apply(p):
    """carry out one plan of _reopen_plan (kind "complete" or "reopen")."""
    import datetime
    run, root, cfg, rid, T = p["run"], p["root"], p["cfg"], p["rid"], p["T"]
    now = datetime.datetime.now().isoformat(timespec="seconds")
    if p["kind"] == "complete":
        if p["newcap"] is not None:
            cfg["subcrit"]["cap"] = cfg["subcrit"]["params"]["cap"] = p["newcap"]
            h = cfg["history"][-1]
            h.setdefault("cap_changes", []).append(dict(date=now, cap_from=h.get("cap"), cap_to=p["newcap"]))
            h["cap"] = p["newcap"]
            write_point(run, cfg)
        if p["missing"]:
            add_segments(run, cfg, T)
        _reopen_retire(p, now)
        if not p["todo"]:
            enqueue(root, rid, cfg["tier"], p["rank"])
        return
    cfg2 = {k: v for k, v in cfg.items() if k != "outcome"}
    cfg2["history"] = p["hist"] + [dict(p["entry"], date=now)]
    cfg2["subcrit"] = p["sub"]
    cfg2["auto_extend"] = True
    write_point(run, cfg2)                  # 1. point.json (history first: a crash after this is completed by a rerun)
    add_segments(run, cfg2, T)              # 2. segments + run.sh (the current chain_run.sh)
    _reopen_retire(p, now)                  # 3. FINAL kept, renamed; done / failed queue entry archived
    enqueue(root, rid, cfg["tier"], p["rank"])
    with open(os.path.join(run, "assess.log"), "a") as fh:
        fh.write(f"{now} reopen to t_end {T:g}, cap {p['cap']:g}, under {SUBCRIT_RULES} (from {p['last_done']}; previous "
                 f"outcome {(cfg.get('outcome') or {}).get('verdict')})\n")


def reopen(a):
    """
    campaign.py reopen RUN [RUN ...] --t-end T [--cap C] [--dry-run] [--force] [--queue-rank NN]: FINAL subcritical runs
    continue under the current rules (SUBCRIT_RULES): the current outcome, FINAL text, EARLY_STOP text and subcrit entry
    go into point.json "history" (with the date, both rules versions and caps), FINAL (and with --force EARLY_STOP) are
    removed, segments are added up to T from the final validated state (the last segment's state.nc; run.sh refreshed),
    point.json gets the current subcrit rules with cap C (automatic extensions end there; default SUBCRIT_STAT cap), its
    queue entry in done/ (or failed/) is moved to queue/history/ and a todo entry is written (same rank, or NN + position).
    Refused: not subcritical; running (claimed); not FINAL and not already reopened; unfinished segments; no validated
    state; C below the new t_end; EARLY_STOP "decayed" / "decaying" / runaway unless --force; and, unless --force, when
    the disk check fails (disk_check: home folder + these runs and all queued ones up to their caps against the quota;
    also if du fails or times out). All runs are checked before any is changed: one refusal, nothing is done.
    Idempotent: a run already reopened to >= T under the current rules (no FINAL since) is only completed (missing
    segments / todo entry; an explicit other --cap is applied), never changed again. A run FINAL "not settled (cap)"
    is reopened by a higher --cap; without --t-end it gets one extension step (ext, up to the cap).
    A reopened line member does not advance its line (line_advance; its successors exist).
    """
    if a.t_end in (None, "auto") and a.cap is None:
        raise SystemExit("reopen needs --t-end T (or, to continue a run that ended at its cap, --cap C)")
    runs = list(dict.fromkeys(os.path.abspath(r) for r in [a.run, a.line, *a.more] if r))
    roots = {os.path.dirname(r) for r in runs}
    if len(roots) != 1:
        raise SystemExit(f"reopen: the runs must be in one campaign folder, not {sorted(roots)}")
    tag = "DRY RUN: " if a.dry_run else ""
    plans, refused = [], []
    for k, r in enumerate(runs):
        try:
            p = _reopen_plan(r, a, k)
        except Refused as x:
            refused.append(str(x))
            continue
        plans.append(p)
        print(f"{tag}{p['msg']}")
        if p["kind"] == "reopen":
            try:                            # information only: the current data under the new rules
                res = _stationarity().assess_subcrit(subcrit_series(r, p["cfg"]), p["sub"]["t_stat_min"],
                                                     p["sub"]["params"], p["sub"]["rules"])
                print(f"   current data ({p['last_done']}) under the new rules: {stationarity_summary(res)['why']}")
            except Exception as e:          # noqa: BLE001
                print(f"   (current-data assessment failed: {e})")
    if refused:
        raise SystemExit("\n".join(refused) + ("\nnothing changed (one refusal stops the whole command)"
                                               if len(runs) > 1 else ""))
    todo = [p for p in plans if p["kind"] != "none"]
    if not todo:
        return
    try:
        disk_check(roots.pop(), [(p["run"], p["cfg"], p["cap"]) for p in todo])
    except Refused as x:
        if not a.force:
            raise SystemExit(f"{x}\n{tag}REFUSED, nothing changed")
        print(f"   OVERRIDDEN (--force): {x}")
    if a.dry_run:
        return
    for p in todo:
        _reopen_apply(p)


def add_segments_plan(run, cfg, t_end):
    """names of the segments add_segments(run, cfg, t_end) would create (nothing is written)."""
    segs = seg_names(run)
    t = int(segs[-1][1:]) if segs else 0
    out = []
    while t + 1e-9 < t_end:
        t += cfg["seg"]
        out.append(f"t{int(round(t)):04d}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# continuation lines (subcritical campaign)
# ---------------------------------------------------------------------------------------------------------------
def kb_label(kb):
    """scan-grid index m of kappa_beta = (0.05/sqrt 2) 2^(m/2) as a run-id label: 08, 07.5, 07.25 (bisection)."""
    m = 2.0 * np.log2(kb * np.sqrt(2.0) / 0.05)
    mr = round(m * 100) / 100
    return f"{int(round(mr)):02d}" if abs(mr - round(mr)) < 1e-9 else f"{mr:05.2f}".rstrip("0")


def line_path(root, line):
    return os.path.join(os.path.abspath(root), "lines", f"{line}.json")


class _LineLock:
    """mkdir lock (atomic on NFS) around a read-modify-write of ROOT/lines/LINE.json."""
    def __init__(self, root, line):
        self.d = line_path(root, line)[:-5] + ".lock"

    def __enter__(self):
        import time
        for _ in range(600):
            try:
                os.mkdir(self.d)
                return self
            except FileExistsError:
                time.sleep(1)
        raise SystemExit(f"lock {self.d} held for 10 min: remove it if no line-advance is running")

    def __exit__(self, *exc):
        os.rmdir(self.d)


def _write_line(root, L):
    p = line_path(root, L["line"])
    with open(p + ".tmp", "w") as fh:
        json.dump(L, fh, indent=1)
    os.replace(p + ".tmp", p)


class LinePointExists(Exception):
    """line-advance would create a point that already exists (folder, line history or queue entry)."""


def _line_make_point(root, L, kb, donor_run, role):
    """make + enqueue (rank 0) one line member; returns its run_id. Never makes a point that already exists: its
    folder, an entry in the line's history / points or a queue entry -> LinePointExists (nothing is written)."""
    o = L["make"]
    rid = f"{L['line']}-B{kb_label(kb)}-{o['tier']}"
    if os.path.exists(os.path.join(root, rid)) or any(h.get("run_id") == rid for h in L["history"]) or \
            any(p.get("run_id") == rid for p in L["points"]) or _queue_entries(root, rid):
        raise LinePointExists(rid)
    ns = argparse.Namespace(run=os.path.join(root, rid), point=None, kP=L["kP"], kb=kb, tier=o["tier"], run_id=rid,
                            grid=o["grid"], nu_perp=o["nu_perp"], nu_z=o["nu_z"], seg=o["seg"], cadence=o["cadence"],
                            t_end=o["t_end"], auto_extend=True, ic="continuation", donor=donor_run, scale=None,
                            mode="subcrit", t_stat_min=o["t_stat_min"], line=L["line"], enqueue=True, rank=0,
                            cap=o.get("cap"))
    make(ns)
    L["history"].append(dict(run_id=rid, kb=kb, role=role, donor=os.path.basename(donor_run), verdict=None))
    return rid


def line_make(a):
    """ROOT/lines/LINE.json (ordered kappa_beta list, status per point) + the first point's chain and todo entry. The list
    is followed in the order given, up or down in kappa_beta; every member starts from the last validated state its donor
    has when the member is made (for a FINAL donor: its final state)."""
    import datetime
    root = os.path.abspath(a.run)
    if os.path.exists(line_path(root, a.line)):
        raise SystemExit(f"{line_path(root, a.line)} exists")
    if not a.donor or not a.kb_list or a.kP is None:
        raise SystemExit("line-make ROOT LINE --kP X --donor RUN --kb-list kb1,kb2,...")
    donor = os.path.abspath(a.donor)
    dp = json.load(open(os.path.join(donor, "point.json")))
    if abs(dp["kP"] - a.kP) > 1e-9:
        raise SystemExit(f"donor kP {dp['kP']} != line kP {a.kP}")
    kbs = [float(x) for x in a.kb_list.split(",")]
    if a.dry_run:
        rid = f"{a.line}-B{kb_label(kbs[0])}-{a.tier}"
        q = _queue_entries(root, rid)
        print(f"DRY RUN: would write {line_path(root, a.line)}: points kb {kbs}, bisection depth {a.bisect_depth}; first member:")
        if os.path.exists(os.path.join(root, rid)) or q:
            raise SystemExit(f"{rid} already exists ({q or 'folder'}): line-make would refuse")
        ns = argparse.Namespace(**dict(vars(a), run=os.path.join(root, rid), run_id=rid, kb=kbs[0], point=None, ic="continuation",
                                       donor=donor, mode="subcrit", scale=None, auto_extend=True, enqueue=True, rank=0))
        return make(ns)
    os.makedirs(os.path.join(root, "lines"), exist_ok=True)
    L = dict(line=a.line, kP=a.kP, created=datetime.datetime.now().isoformat(timespec="seconds"),
             donor=dict(run=donor, run_id=dp["run_id"], kb=dp["kb"]),
             make=dict(tier=a.tier, grid=a.grid, nu_perp=a.nu_perp, nu_z=a.nu_z, seg=a.seg, cadence=a.cadence,
                       t_end=a.t_end, t_stat_min=a.t_stat_min, cap=a.cap),
             points=[dict(kb=kb, label=kb_label(kb), run_id=None, status="pending") for kb in kbs],
             phase="scan", last_saturated=dict(run=donor, run_id=dp["run_id"], kb=dp["kb"]),
             bisect=dict(depth=a.bisect_depth, level=0, bracket=None, edge=None), status="active", history=[])
    with _LineLock(root, a.line):
        rid = _line_make_point(root, L, kbs[0], donor, "scan")
        L["points"][0].update(run_id=rid, status="queued")
        L["current"] = rid
        _write_line(root, L)
    print(f"{line_path(root, a.line)}: {len(kbs)} points kb {kbs}; first {rid} queued")


def _cap_may_advance(oc):
    """a "not saturated (cap)" member may advance only if E_turb has no significant negative trend over the last
    DECAYING_WIN and <max_y dBx> >= DBX_MAX there (Will 2026-12-06). Tiny-grid tests only: CAMPAIGN_TEST_LINE_CAP_OK=1
    lets every cap member advance (short test runs rarely meet the error criterion)."""
    if os.environ.get("CAMPAIGN_TEST_LINE_CAP_OK") == "1":
        return True
    tr = oc.get("trend500", {})
    s, sg = tr.get("slope", np.nan), tr.get("sigma", np.nan)
    neg = np.isfinite(s) and s < 0 and -s > DECAYING_NSIG * sg
    return (not neg) and tr.get("dbx_mean", 0.0) >= DBX_MAX


def line_advance(a):
    """
    called by the lane worker after a line member's FINAL (idempotent: does nothing unless the current member
    has FINAL and has not been processed). Scan phase: saturated (or "not saturated (cap)" that may advance) ->
    next kappa_beta from this run's final state; decayed / decaying -> edge between the last saturated point and
    this one, then BISECT_DEPTH levels at the geometric mean of the bracket, each from the last saturated state;
    then the line is "done". Cap that may not advance, runaway or a missing outcome -> "paused: needs Will".
    """
    root = os.path.abspath(a.run)
    with _LineLock(root, a.line):
        L = json.load(open(line_path(root, a.line)))
        if L["status"] != "active":
            print(f"line {a.line}: status '{L['status']}': nothing to do")
            return
        rid = L["current"]
        run = os.path.join(root, rid)
        if not os.path.exists(os.path.join(run, "FINAL")):
            print(f"line {a.line}: current member {rid} not FINAL: nothing to do")
            return
        pj = json.load(open(os.path.join(run, "point.json")))
        if any(x.get("action") == "reopen" for x in pj.get("history") or []):
            print(f"line {a.line}: current member {rid} was reopened (point.json history): a reopened member never "
                  "advances its line; nothing done (Will decides)")
            return
        oc = pj.get("outcome")
        v = oc["verdict"] if oc else "missing outcome"
        h = next(x for x in L["history"] if x["run_id"] == rid)
        if h.get("verdict") is not None:
            print(f"line {a.line}: {rid} already processed (verdict {h['verdict']}): nothing to do")
            return
        h["verdict"] = v
        kb = h["kb"]
        sat = v == "saturated" or (v in ("not saturated (cap)", "not settled (cap)") and _cap_may_advance(oc))
        dec = v in ("decayed", "decaying")
        if v in ("not saturated (cap)", "not settled (cap)"):
            h["cap_may_advance"] = bool(sat)
        if L["phase"] == "scan":
            p = next(x for x in L["points"] if x["run_id"] == rid)
            p["status"] = v
            if sat:
                L["last_saturated"] = dict(run=run, run_id=rid, kb=kb)
                nxt = next((x for x in L["points"] if x["status"] == "pending"), None)
                if nxt is None:
                    L["status"] = "done"
                    L["bisect"]["edge"] = "no decayed point in the list"
                else:
                    try:
                        nid = _line_make_point(root, L, nxt["kb"], run, "scan")
                        nxt.update(run_id=nid, status="queued")
                        L["current"] = nid
                    except LinePointExists as e:
                        L["status"] = f"paused: next point {e} already exists (needs Will)"
            elif dec:
                for x in L["points"]:
                    if x["status"] == "pending":
                        x["status"] = "skipped (beyond the edge)"
                L["phase"] = "bisect"
                L["bisect"]["bracket"] = [L["last_saturated"]["kb"], kb]
                L["bisect"]["bracket_runs"] = [L["last_saturated"]["run_id"], rid]
            else:
                L["status"] = "paused: needs Will"
        else:
            b = L["bisect"]
            b["level"] += 1
            if sat:
                L["last_saturated"] = dict(run=run, run_id=rid, kb=kb)
                b["bracket"], b["bracket_runs"] = [kb, b["bracket"][1]], [rid, b["bracket_runs"][1]]
            elif dec:
                b["bracket"], b["bracket_runs"] = [b["bracket"][0], kb], [b["bracket_runs"][0], rid]
            else:
                L["status"] = "paused: needs Will"
        if L["status"] == "active" and L["phase"] == "bisect":     # the edge was just found, or a bisection ended
            b = L["bisect"]
            if b["level"] >= b["depth"]:
                L["status"] = "done"
                b["edge"] = f"kappa_beta in ({min(b['bracket']):.6g}, {max(b['bracket']):.6g}) " \
                            f"[{b['bracket_runs'][1]} decayed/decaying, {b['bracket_runs'][0]} saturated]"
            else:
                kb_mid = float(np.sqrt(b["bracket"][0] * b["bracket"][1]))
                try:
                    nid = _line_make_point(root, L, kb_mid, L["last_saturated"]["run"], f"bisect {b['level'] + 1}")
                    L["current"] = nid
                except LinePointExists as e:
                    L["status"] = f"paused: next point {e} already exists (needs Will)"
        _write_line(root, L)
    print(f"line {a.line}: {rid} -> {v}; status {L['status']}, phase {L['phase']}"
          + (f", next {L['current']}" if L["status"] == "active" else "")
          + (f"; edge {L['bisect']['edge']}" if L["bisect"].get("edge") else ""))


def e_ref(a):
    """time-averaged total energy E (and E_turb) of a finished chain over its statistics window (assess rule)."""
    _imports()
    import two_state as ts
    import zpinch_runtools as zr
    from f_analyse import t_saturation
    run = os.path.abspath(a.run)
    cfg = json.load(open(os.path.join(run, "point.json")))
    sr = subcrit_series(run, cfg)
    t_sat = t_saturation(sr["t0d"], sr["q"])
    t_s = float(np.ceil((t_sat + T0_OFFSET) / 10.0) * 10.0)
    t_end = float(sr["t"][-1])
    tg = np.arange(t_s, t_end + 1e-9, ts.DT)
    from flucs.systems.zpinch_fourier.zpinch_readers import load_diag
    done = [x for x in seg_names(run) if os.path.exists(os.path.join(run, x, "SEG_OK"))]
    t0, d0 = load_diag([os.path.join(run, x, "output.0d.nc") for x in done], "energy", ["E"])
    o = np.argsort(t0, kind="stable")
    mE, eE, _, _ = zr.mean_and_error(np.interp(tg, t0[o], d0["E"][o]))
    mT, eT, _, _ = zr.mean_and_error(np.interp(tg, sr["t"], sr["E_turb"]))
    print(f"{cfg['run_id']}: stats {t_s:g}..{t_end:g}: <E> = {mE:.4f} +- {eE:.4f}, <E_turb> = {mT:.4f} +- {eT:.4f}, "
          f"<E_line> = {mE - mT:.4f}")
    return mE


def workers(a, root=None, stamp=None):
    """fresh worker folders ROOT/workers/W<stamp>-<k>-<gpu>/ (run.sh = lane_worker.sh, lane.cfg); prints the
    queue.sh commands. --camp PATH writes CAMP=PATH into lane.cfg (the campaign.py the worker and its chains use;
    default in lane_worker.sh / chain_run.sh: ~/flucs_work/runs/stage4a/campaign.py)."""
    import time
    root = os.path.abspath(root or a.run)
    stamp = stamp or time.strftime("%m%d%H%M")
    cmds = []
    for spec in a.workers.split(","):
        g, n = spec.split(":")
        for _ in range(int(n)):
            w = os.path.join(root, "workers", f"W{stamp}-{len(cmds):02d}-{g}")
            os.makedirs(w)
            shutil.copy(LANE, os.path.join(w, "run.sh"))
            with open(os.path.join(w, "lane.cfg"), "w") as fh:
                fh.write(f'ROOT="{root}"\nCLASSES="{CLASSES[g]}"\nGPU="{g}"\n'
                         + (f'CAMP="{os.path.abspath(a.camp)}"\n' if getattr(a, "camp", None) else ""))
            cmds.append(f"~/flucs_work/queue.sh submit --gpu {g} {w}")
    return cmds


def steps_per_rva(n0sq):
    """time steps per R/vA vs drive N0^2 = 2 kb kP: Stage 3e anchors A2/A4 (1.28): 1180-1280/1120, A3b (1.81) 2065,
    A3a (2.56) 2825 (ssprk3e, CFL 0.5, same k_perp grid in T1-T3). Linear fit; beyond 2.56 an extrapolation."""
    return max(1100.0, 1270.0 * n0sq - 425.0)


def read_speed(path):
    sp = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        tier, gpu, ms = line.split()[:3]
        sp[(tier, gpu)] = float(ms)
    return sp


GPU_N = dict(h200=4, a100=2, rtx=2)             # physical GPUs with Will's priority (sinfo 2026-11-16)
CLASSES = dict(h200="T2 T1", a100="T2 T1", rtx="T1")   # which to-do lists a worker on that GPU type takes, in order


def jobs_with_cost(sp):
    jobs = []
    for r in points(write=False):
        tier, n0 = r["tier"], float(r["N0sq"])
        tin = t_initial(float(r["gamma_damped"]))
        nst = steps_per_rva(n0) * tin
        # + run-time diagnostic overhead at production cadence (Stage 4b, H200: T1 2.9 %, T2 1.6 %; T3 as T2)
        ovh = dict(T1=0.029, T2=0.016, T3=0.016)[tier]
        h = {g: nst * sp[(tier, g)] * (1 + ovh) / 3.6e6 for g in GPU_N if (tier, g) in sp}
        jobs.append(dict(r, t_init=tin, steps=nst, h=h, extrap=n0 > 2.56))
    return jobs


def simulate_lanes(jobs, ext=1.0, gpu_n=GPU_N):
    """the lane workers' policy (lane_worker.sh): each GPU, when free, claims the longest remaining run (by H200
    cost) from its first non-empty class list (CLASSES) and runs it to the end (in-chain extensions: duration x ext).
    Returns makespan (h), per-GPU [(run_id, start, end)], per-type time at which its lists are exhausted."""
    import heapq
    todo = {c: sorted([j for j in jobs if j["tier"] == c], key=lambda j: -j["h"]["h200"]) for c in ("T1", "T2")}
    free = [(0.0, g, k) for g in gpu_n for k in range(gpu_n[g])]
    heapq.heapify(free)
    lanes = {(g, k): [] for g in gpu_n for k in range(gpu_n[g])}
    end = {}
    while free:
        t, g, k = heapq.heappop(free)
        j = next((todo[c].pop(0) for c in CLASSES[g].split() if todo[c]), None)
        if j is None:
            end[(g, k)] = t
            continue
        d = j["h"][g] * ext
        lanes[(g, k)].append((j["run_id"], t, t + d))
        heapq.heappush(free, (t + d, g, k))
    return max(end.values()), lanes, end


def plan(a):
    sp = read_speed(a.speed)
    jobs = jobs_with_cost(sp)
    gpus = list(GPU_N)
    tot = {g: sum(j["h"].get(g, 0) for j in jobs) for g in gpus}
    out = [f"# campaign plan (campaign.py plan, speed file {a.speed}); {len(jobs)} points, initial lengths "
           f"(in-chain extensions: + {EXT:g} R/vA per step of the rule; '+50 %' rows assume 1.5 x every run)",
           "# GPU-h per point = steps_per_rva(N0^2) x t_init x ms/step x (1 + diag overhead 2.9 % T1 / 1.6 % T2); '*' = N0^2 > 2.56 (extrapolated cost); "
           "disk_GB = on-disk per run at t_init (state + outputs + summary without snapshot)",
           "run_id            tier  N0^2  gamma_d t_init  steps/RvA " + " ".join(f"{g + '_h':>7s}" for g in gpus)
           + "  disk_GB"]
    for j in jobs:
        dk = DISK_STATE[j["tier"]] + DISK_OUT[j["tier"]] * j["t_init"] / 100 + DISK_FIXED
        out.append(f"{j['run_id']:17s} {j['tier']}  {float(j['N0sq']):5.2f}  {float(j['gamma_damped']):.3f} "
                   f"{j['t_init']:6.0f} {steps_per_rva(float(j['N0sq'])):9.0f}{'*' if j['extrap'] else ' '} "
                   + " ".join(f"{j['h'].get(g, np.nan):7.1f}" for g in gpus) + f"  {dk:7.3f}")
    out.append("TOTAL GPU-h if all on one type: " + ", ".join(f"{g} {tot[g]:.0f}" for g in gpus)
               + f"; lower bound with all {sum(GPU_N.values())} GPUs busy: "
               f"{tot['h200'] / sum(GPU_N[g] * tot['h200'] / tot[g] for g in gpus) / 24:.2f} days")
    out.append("")
    out.append(f"LANES (queue policy): one GPU job = one worker (lane_worker.sh) that claims runs from shared to-do lists "
               f"queue/todo/T2, T1 (longest first) and runs each chain to its end ON THE NODE, extensions included, "
               f"without releasing the GPU; it exits only when no eligible run is left. h200/a100 take T2 then T1; "
               f"rtx only T1 (fp64 6.6x slower). Workers submitted: h200 {GPU_N['h200']}+1, a100 {GPU_N['a100']}+1, "
               f"rtx {GPU_N['rtx']}+1 = {sum(GPU_N.values()) + 3} jobs (queue.sh limits 8/4/4, total 16).")
    for ext in (1.0, 1.5):
        mk, lanes, end = simulate_lanes(jobs, ext)
        out.append(f"-- lane simulation, run lengths x {ext:g}: wall-clock {mk / 24:.2f} days (all GPUs free at start)")
        for (g, k), L in lanes.items():
            h = sum(e - s for _, s, e in L)
            out.append(f"   {g}#{k}: {len(L):2d} runs, {h:5.1f} h, ends {end[(g, k)] / 24:4.2f} d: "
                       + " ".join(r.split('-')[0] + ('' if r.endswith('T2-k8') else '(T1)') for r, _, _ in L))
    mk1, _, end1 = simulate_lanes(jobs, 1.0)
    out.append(f"PENDING JOBS: 3 at all times (the '+1' worker of each type) until that type's lists are empty "
               f"(x1: h200 {min(v for (g, _), v in end1.items() if g == 'h200') / 24:.2f} d, "
               f"a100 {min(v for (g, _), v in end1.items() if g == 'a100') / 24:.2f} d, "
               f"rtx {min(v for (g, _), v in end1.items() if g == 'rtx') / 24:.2f} d); a freed GPU (worker exit/crash, "
               f"or a non-priority job ending on a GPU we do not hold yet) goes to it at once; it then claims what is "
               f"left or exits within seconds. A crashed worker's claim is adopted by the next worker (sacct state).")
    out.append("If non-priority jobs hold some GPUs at submission (6 h, not preemptible), those lanes start up to 6 h late.")
    out.append("")
    dk = {x: sum(DISK_STATE[j["tier"]] + DISK_OUT[j["tier"]] * x * j["t_init"] / 100 + DISK_FIXED for j in jobs)
          for x in (1.0, 1.5)}
    snap = sum(DISK_SNAP[j["tier"]] for j in jobs)
    peak = sum(2 * DISK_STATE["T2"] for _ in range(sum(GPU_N.values())))
    out.append("QUOTA: 52 GB free (Will, 2026-11-16: 98 of 150 GB used).")
    out.append(f"DISK (on disk, ZFS-compressed; apparent sizes ~2-3x larger for states): kept per run = one state.nc + "
               f"outputs + summary .nc WITHOUT snapshot: {dk[1.0]:.1f} GB (x1.5 lengths {dk[1.5]:.1f} GB); "
               f"+ {snap:.1f} GB if every summary carries the float32 snapshot; transient while running "
               f"<= {peak:.1f} GB (previous state + new restart per running job). Per run: T1 "
               f"{DISK_STATE['T1'] + DISK_OUT['T1'] * 5.5 + DISK_FIXED:.2f}, T2 "
               f"{DISK_STATE['T2'] + DISK_OUT['T2'] * 5.2 + DISK_FIXED:.2f} GB at ~550/520 R/vA.")
    # per-output breakdown: MB on disk per 100 R/vA (T1 measured on realtest A2-T1-k8 t 0-500, du; T2 = T1 x the
    # growth of the record size with nz: maps / kytavg x 2 (k_z bins), 1d / shells x 1.1, others unchanged)
    # Stage 4b: 1d +14 kB/record (Elsasser, |k_x| spectra; T2 +2.7 kB more for the k_z W), maps + zp_kxky 176.5 kB per
    # record (both measured on V1, apparent = on disk for float data)
    per100 = [("0d (0.1)", 0.62, 0.62), ("1d spectra+profiles (1)", 3.82, 4.33), ("maps zp_maps (5, 0.5-win.)", 1.39, 2.78),
              ("maps zp_kxky (5, 0.5-win.)", 3.53, 3.53),
              ("kpar (5)", 0.04, 0.04), ("kyt (1)", 0.88, 0.88), ("kytavg streamer (25)", 1.35, 2.70),
              ("shells (5)", 0.26, 0.29), ("slices (10)", 0.98, 0.98)]
    L = dict(T1=550, T2=520)
    out.append("")
    out.append("DISK PER RUN (MB on disk; run lengths T1 550, T2 520 R/vA = mean t_init; apparent sizes in brackets)")
    out.append(f"  {'item':28s} {'T1 /100RvA':>10s} {'T2 /100RvA':>10s} {'T1 run':>8s} {'T2 run':>8s}")
    for n, x1, x2 in per100:
        out.append(f"  {n:28s} {x1:10.2f} {x2:10.2f} {x1 * L['T1'] / 100:8.1f} {x2 * L['T2'] / 100:8.1f}")
    o1, o2 = (sum(x[i] for x in per100) for i in (1, 2))
    out.append(f"  {'run-time outputs, total':28s} {o1:10.2f} {o2:10.2f} {o1 * 5.5:8.1f} {o2 * 5.2:8.1f}")
    out.append(f"  {'state.nc (one, float64)':28s} {'':10s} {'':10s} {'80 (273)':>8s} {'159 (545)':>8s}")
    out.append(f"  {'summary .nc, no snapshot':28s} {'':10s} {'':10s} {2.1:8.1f} {2.1:8.1f}")
    out.append(f"  {'summary snapshot (float32)':28s} {'':10s} {'':10s} {38.2:8.1f} {79.0:8.1f}")
    out.append(f"  {'logs, inputs, timing':28s} {'':10s} {'':10s} {0.5:8.1f} {0.5:8.1f}")
    t1 = 80 + o1 * 5.5 + 2.6
    t2 = 159 + o2 * 5.2 + 2.6
    out.append(f"  TOTAL kept, no snapshot: T1 {t1:.0f} MB, T2 {t2:.0f} MB (with snapshot {t1 + 38:.0f} / {t2 + 79:.0f}); "
               f"T2 doubled by one extension (+500): {t2 + o2 * 5:.0f} MB; T2 at the cap (~1600 R/vA): "
               f"{159 + o2 * 16 + 2.6:.0f} MB")
    out.append("  CUTS: (1, adopted) summary without snapshot: -38/-79 MB, regenerable any time from state.nc "
               "(flucs_summary_nc.py RUN, ~1 min). (2) zlib on state.nc: 0 on disk (ZFS already compresses the padded "
               "zeros: 273 -> 80 MB); only smaller apparent size / copies (tools/compress_state.py, lossless, tested). "
               "(3) optional, only if the quota is tighter than 0.3 GB/run at the cap: slices every 20 (-0.5 MB/100) "
               "and kytavg windows 50 (-1.4/-2.7 MB/100). Not proposed: coarser maps (state-conditioned dissipation "
               "maps need windows << two-state residence times) or fewer 0d/1d records (analysis inputs). Only ONE "
               "state.nc per run (chain policy) and no other 3D data.")
    txt = "\n".join(out) + "\n"
    open(os.path.join(HERE, "campaign_plan.txt"), "w").write(txt)
    print(txt)


def lanes(a):
    """create a production (or test) root: ROOT/<run_id>/ chains (auto_extend), ROOT/queue/todo/<tier>/NN_<run_id>
    (NN = rank by H200 cost, longest first), and fresh worker folders ROOT/workers/W<stamp>-<gpu>-<k>/ (run.sh =
    lane_worker.sh, lane.cfg). Prints the queue.sh commands. Existing run folders / queue entries are kept."""
    import time
    root = os.path.abspath(a.run)
    sp = read_speed(a.speed)
    jobs = sorted(jobs_with_cost(sp), key=lambda j: -j["h"]["h200"])
    if a.only:
        keep = a.only.split(",")
        jobs = [j for j in jobs if any(j["run_id"].startswith(k) for k in keep)]
    q = os.path.join(root, "queue")
    for d in ("todo/T1", "todo/T2", "claimed", "done", "failed"):
        os.makedirs(os.path.join(q, d), exist_ok=True)
    known = {e.split("_", 1)[1] for d in ("todo/T1", "todo/T2", "claimed", "done", "failed")
             for e in os.listdir(os.path.join(q, d)) if "_" in e and not e.endswith(".owner")}
    for rank, j in enumerate(jobs):
        rd = os.path.join(root, j["run_id"])
        if not os.path.exists(rd):
            make(argparse.Namespace(run=rd, point=j["run_id"], kP=None, kb=None, tier=None, run_id=None, grid=a.grid,
                                    nu_perp=a.nu_perp, nu_z=a.nu_z, seg=a.seg, cadence=a.cadence, t_end=a.t_end,
                                    auto_extend=True))
        if j["run_id"] not in known:
            with open(os.path.join(q, "todo", j["tier"], f"{rank:02d}_{j['run_id']}"), "w") as fh:
                fh.write(j["run_id"] + "\n")
    cmds = workers(a, root, time.strftime("%m%d%H%M"))
    print(f"{root}: {len(jobs)} runs queued ({sum(j['tier'] == 'T2' for j in jobs)} T2, "
          f"{sum(j['tier'] == 'T1' for j in jobs)} T1); {len(cmds)} worker folders:")
    print("\n".join(cmds))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["points", "plan", "make", "extend", "assess", "lanes", "check-decay",
                                     "line-make", "line-advance", "e-ref", "workers", "reopen", "recheck-decay"])
    ap.add_argument("run", nargs="?", help="RUN folder, or ROOT for lanes / workers / line-make / line-advance")
    ap.add_argument("line", nargs="?", default=None, help="line-make / line-advance: line name, e.g. L04")
    ap.add_argument("more", nargs="*", help="reopen, recheck-decay: further RUN folders (checked together)")
    ap.add_argument("--speed", default=os.path.join(HERE, "speed.txt"))
    ap.add_argument("--point", default=None)
    ap.add_argument("--kP", type=float)
    ap.add_argument("--kb", type=float)
    ap.add_argument("--tier", default="T2")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--grid", default=None, help="nx,ny,nz (tests)")
    ap.add_argument("--nu-perp", type=float, default=None)
    ap.add_argument("--nu-z", type=float, default=None)
    ap.add_argument("--seg", type=float, default=SEG)
    ap.add_argument("--cadence", default="production", choices=list(CADENCE))
    ap.add_argument("--t-end", default="auto")
    ap.add_argument("--apply", action="store_true", help="assess: apply the verdict (extend in place / write "
                    "FINAL); recheck-decay: write the new outcomes (default: dry run)")
    ap.add_argument("--auto-extend", action="store_true", help="make: chain applies the extension rule itself")
    ap.add_argument("--only", default="", help="lanes: comma list of run_id prefixes")
    ap.add_argument("--workers", default="h200:5,a100:3,rtx:3", help="lanes: worker folders per GPU type")
    # subcritical campaign options (make / line-make / workers)
    ap.add_argument("--ic", default=None, choices=["kick", "kick+streamer", "continuation", "scaled"])
    ap.add_argument("--kick-energy", type=float, default=None, help="kick box energy E (E_ref: campaign.py e-ref RUN)")
    ap.add_argument("--kick-seed", type=int, default=SEED)
    ap.add_argument("--kick-nz", type=int, default=None, help="draw the kick's field on this nz (<= the run's) and zero-pad it "
                    "in k_z: --kick-nz 256 on T2 starts from the field of the T1 kick with the same seed")
    ap.add_argument("--kick-kperp-max", type=float, default=KICK["kperp_max"])
    ap.add_argument("--kick-kz-max", type=float, default=KICK["kz_max"])
    ap.add_argument("--kick-partition", default=None, help="four fractions uperp,bperp,dbpar,upar")
    ap.add_argument("--streamer", default=None, help=f"A,R for --ic kick+streamer (default {STREAMER_A},{STREAMER_R})")
    ap.add_argument("--donor", default=None, help="donor RUN folder (its final validated state is copied)")
    ap.add_argument("--scale", default=None, help="s_Phi,s_Psi,s_dBpar,s_upar ([restart] scale_fields)")
    ap.add_argument("--mode", default="prod", choices=["prod", "subcrit"])
    ap.add_argument("--t-stat-min", type=float, default=None, help="subcrit: earliest statistics start")
    ap.add_argument("--enqueue", action="store_true", help="make: todo entry in the parent folder's queue")
    ap.add_argument("--rank", type=int, default=10, help="make --enqueue: NN of the todo entry (claim order)")
    ap.add_argument("--kb-list", default=None, help="line-make: comma list of kappa_beta, in line order")
    ap.add_argument("--bisect-depth", type=int, default=BISECT_DEPTH)
    ap.add_argument("--camp", default=None, help="workers: campaign.py for the workers and their chains")
    ap.add_argument("--dry-run", action="store_true", help="reopen, make, line-make: print what would be done, "
                    "change nothing")
    ap.add_argument("--force", action="store_true", help="reopen: also a run whose EARLY_STOP is a decay / runaway, "
                    "and also when the disk check refuses")
    ap.add_argument("--cap", type=float, default=None, help="reopen, make --mode subcrit, line-make: end of the automatic extensions (default "
                    f"{SUBCRIT_STAT['cap']:g}); reopen without --t-end: one extension step beyond the current end")
    ap.add_argument("--queue-rank", type=int, default=None, help="reopen: NN of the todo entry (claim order; several "
                    "runs: NN, NN+1, ... in the order given; default: the rank of its archived done entry)")
    a = ap.parse_args()
    if a.more and a.what not in ("reopen", "recheck-decay"):
        ap.error(f"unrecognized arguments: {' '.join(a.more)}")
    if a.cap is not None and a.what not in ("reopen", "make", "line-make"):
        ap.error("--cap is an option of reopen, make and line-make")
    if a.dry_run and a.what not in ("reopen", "make", "line-make", "recheck-decay"):
        ap.error("--dry-run is an option of reopen, make and line-make (recheck-decay: the default)")
    if a.dry_run and a.apply:
        ap.error("--dry-run and --apply exclude each other")
    if a.what in ("make", "extend", "assess", "plan", "lanes", "check-decay", "line-make", "line-advance", "e-ref",
                  "reopen", "recheck-decay"):
        {"make": make, "extend": extend, "assess": assess, "plan": plan, "lanes": lanes, "check-decay": check_decay,
         "line-make": line_make, "line-advance": line_advance, "e-ref": e_ref, "reopen": reopen, "recheck-decay": recheck_decay}[a.what](a)
        return
    if a.what == "workers":
        cmds = workers(a)
        print(f"{len(cmds)} worker folders:\n" + "\n".join(cmds))
        return
    rows = points()
    ns = sum(r["regime"] == "supercritical" for r in rows)
    print(f"{len(rows)} unstable points: {ns} supercritical (T2), {len(rows) - ns} interchange-only (T1); "
          f"slow (gamma_damped < 0.05): {[r['run_id'] for r in rows if r['slow']]}")
    for r in rows:
        print(f"{r['run_id']:16s} kP {r['kappaP']:7.4f} kb {r['kappaBeta']:7.4f} {r['regime']:13s} "
              f"N0^2 {r['N0sq']:6.3f} gamma {r['gamma_ideal']:.3f} ({r['mode_ideal']}) "
              f"damped {r['gamma_damped']:.3f} ({r['mode_damped']}){'  SLOW' if r['slow'] else ''}")


if __name__ == "__main__":
    main()
