# Running the Z-pinch system in FLUCS (quick guide)

Everything below runs from `~/flucs_work`. FLUCS code: `flucs/` (branch `zpinch`); the system is
`flucs/src/flucs/systems/zpinch_fourier/` (defaults in `zpinch_fourier.toml`, generic ones in
`flucs/src/flucs/systems/flucs_system.toml`). Python for analysis: `PY=~/flucs_work/.venv/bin/python` (has tomli, netCDF4, matplotlib, cupy).

## 1. input.toml

Minimal production example (tier T2 at A3a, white noise, one 50-R/vA segment). Comments list the alternatives used so far.

```toml
[setup]
system = "ZPinchFourier"
solver = "FourierSolver"
precision = "double"
linear = false                 # true = linearised system (Stage 2 tests)

[dimensions]
nx = 256                       # PADDED grid (curvy3d convention): modes = 2*((n-1)//3)+1 in x, z; ny//3+1 in k_y >= 0
ny = 128                       #   256 x 128 x 512 -> 171 x 85 x 341 modes (T2);  256 x 128 x 256 -> 171 x 85 x 171 (T1)
nz = 512
# Lx = 12.566370614359172      # defaults: Lx = 4 pi, Ly = Lz = 2 pi (anchor box). Square box: Lx = 6.283185307179586

[parameters]
kb = 1.13137085                # A2 0.28284271 / 2.2627417;  A3b 1.6 / 0.56568542;  A4 0.8 / 0.8
kP = 1.13137085

[timestepping]
method = "ssprk3e"

[time]
dt_max = 0.01
tfinal = 50.0                  # = DURATION of this run/segment (time continues from a restart)
max_cfl = 0.5

[hyperdissipation]             # rate nu * k^(2 power) on each field
kperp = 4e-11                  # k^8: T1/T2 4e-11; curvy3d Y grid 4.44089e-12;  k^4 (power 2): 2e-4 (= R0)
kperp_power = 4
kz = 5.9e-16                   # T2 5.9e-16, T1 7.5e-14;  k^4 (power 2): 8e-6 (= R0)
kz_power = 4

[init]
method = "white_noise"         # "plugin" noise, as curvy3d; amplitude = per-mode amplitude
amplitude = 1e-05
rand_seed = 257
# method = "single_mode"; modes = [[kx, ky, kz], ...] (ky >= 0); eigenvector = true      (linear tests)
# method = "streamer"; energy = 1.0; noise_energy = 1e-6                                   (streamer eigenmode + noise)
# method = "curvy3d_snapshot"; file = "/path/to/curvy3d.nc"; index = 6                     (start from a curvy3d snapshot;
#                                                           index = snapshot number, t = index * save_time; grids must match)

[output]
write_steps = 500              # steps between flushes to disk

[output.0d]                    # -> output.0d.nc, every 10 steps
save_steps = 10
diags = [{name = "energy", options = {invariants = true, stop_dt_min = 1e-05, stop_persist_time = 5.0}}]
# energy options: invariants (W_zeta+-, W_Z+- budgets), save_nonlinear (NL transfer; one extra NL evaluation),
#   stop_q_over_qmhd = 1000.0 (runaway stop), stop_dt_min = 1e-5, stop_persist_time = 5.0 (criterion must hold 5 R/vA),
#   kx_split = true (E_kx0, E_kxn0, E_kz0 and kx=0 parts; default on), stop_kxn0_over_kx0 = <ratio> (secondary-instability tests)

[output.1d]                    # -> output.1d.nc: shell spectra of E, its parts, Q and D
save_steps = 500
diags = [{name = "energy_1d"}]  # options = {spectra = ["kperp", "kz", "kx", "ky"]}  (default ["kperp"])

[restart]
# restart_from = "../t0050/restart.nc"   # continue from another run's final state (3D state, also converter input)
write_restart_file = true
write_steps = 20000
```

Long runs = a chain of 50-R/vA segments `RUN/t0050, RUN/t0100, ...`, each restarting from the previous one, plus a
`RUN/run.sh` that runs them in order and stops the chain after an "Early stop". Generate them with a script; template:
`runs/stage3e/make_inputs.py` (edit RUNS/TIERS/POINTS, run once; it refuses to overwrite folders).

## 2. Run it on the queue

```bash
~/flucs_work/queue.sh submit runs/myrun                 # folder with input.toml (single run) or run.sh (chain / any GPU script)
~/flucs_work/queue.sh submit runs/a runs/b              # one job, a then b
~/flucs_work/queue.sh status                            # state, progress lines, last line of each run.log (max 3 active jobs)
tail -n 3 runs/myrun/t0050/run.log                      # time, dt, wall-time estimate; ends with "flucs given in ... (N steps)"
```
Direct (GPU node): `cd RUN && ~/flucs_work/.venv/bin/flucs --run --io_path . > run.log 2>&1`.

## 3. Read output.0d.nc

Variables are in group `0/energy` (time in group `0`). Box averages; Q_over_QMHD = Qhat/L_y^2/Q_MHD.
```python
from netCDF4 import Dataset
d = Dataset("runs/myrun/t0050/output.0d.nc"); g = d["0"]; e = g["energy"]
t, q, E, kx0 = g["time"][:], e["Q_over_QMHD"][:], e["E"][:], e["E_kx0"][:]
# also: E_uperp E_bperp E_dbpar E_upar Qhat Qhat_es Qhat_em injection D D_kperp D_kz dEdt budget_error dt (group 0)
#       dbpar2 dbperp2 dby2, E_kxn0 E_kz0 f_kx0_<part>, zplus/zminus/Zpplus/Zpminus (+ _inj _exch _diss _budget_error)
```
For a chain, concatenate the segments' series (each segment's time continues from the previous one).

## 4. Convert FLUCS states to curvy3d format

```bash
$PY runs/tools/flucs_to_curvy3d.py runs/myrun/t0[1-5]*0/restart.nc --out runs/myrun_state/myrun.nc --run-id myrun \
    --series $(ls runs/myrun/t*/output.0d.nc | paste -sd,) [--t-offset 300]    # offset if FLUCS t=0 was curvy3d t=300
```
Snapshot of time t goes to index t/save_time (default 50). Grid, box, kP, kb and hyperviscosity are taken from the
states and written into the file's `input` string, so the curvy3d diagnostics read it unchanged. ~150 MB per T2 state.

## 5. Diagnostics

```bash
C=reference/curvy3d
$PY $C/dissipation_map.py runs/myrun_state/myrun.nc --tmin 300 --tmax 500 --out runs/myrun_state/dmap_300-500.png \
    > runs/myrun_state/dmap_300-500.txt          # E, b_rms, E_kx0/E per snapshot; where D sits in (k_perp, k_z); cut-offs
$PY $C/kpar_spectrum.py runs/myrun_state/myrun.nc --tmin 300 --tmax 500 [--gpu] --out runs/myrun_state/kpar_300-500.png \
    > runs/myrun_state/kpar_300-500.txt          # per-shell kz_rms, k_par, k_par,wr, chi; --gpu needs a GPU (queue run.sh)
$PY runs/tools/two_state.py stage3e              # two-state (H/L) table + plot into runs/stage3e/; add the run to the
                                                 # RUNS dict at the top first: "F:name": [("f", path/to/output.0d.nc, t_offset), ...]
```
Average dissipation_map / kpar_spectrum only over snapshots of ONE state (H or L): mixing states smears the cut-offs.
Zonal/streamer fractions per snapshot (E_kx0/E, E_ky0/E, zonal shear): `runs/stage3e/e1_zonal.py` (edit RUNS).

All of the above for one segment-chain run, with a pass/fail table per state (runaway, kz_rms at k_d, outer-third
energy / dissipation and pile-up in k_perp and k_z, b_rms, the two cut-offs, two-state stats), written to RUN/analysis.txt:
```bash
$PY runs/stage3e/e_analyse.py runs/stage3e/A3a-T2-k8 [--t0 100] [--t-offset 0] [--no-dmap] [--keep-nc]
```

## 6. Stage 4 production chains (runs/stage4a/campaign.py, chain_run.sh)
```
PY=~/flucs_work/.venv/bin/python; C=~/flucs_work/runs/stage4a/campaign.py
$PY $C make runs/<new>/P07B05-T2-k8 --point P07B05     # chain folder: point.json, run.sh, t0100..t<t_init>/input.toml
~/flucs_work/queue.sh submit runs/<new>/P07B05-T2-k8      # one job = the whole chain (resubmit the same folder to continue)
$PY $C assess runs/<new>/P07B05-T2-k8                    # extension rule: FINAL, or the exact 'extend' command to run
$PY $C extend runs/<new>/P07B05-T2-k8 --t-end 1000       # adds segments; resubmit the folder
$PY $C plan                                               # campaign_plan.txt (GPU-h per GPU type, wall days, disk)
```
- Segments of 100 R/vA; production cadence of the run-time outputs (0d 0.1, 1d/kyt 1, maps/kpar/shells 5, slices 10,
  kytavg 25 R/vA); white noise 1e-5 seed 257. Only the latest VALIDATED state is kept: `tEEEE/state.nc` + `SEG_OK`
  (FLUCS writes restart.nc; tools/check_state.py checks grid, finite values and time before it is renamed; the previous
  state is deleted only afterwards). A killed job loses at most the running segment. `EARLY_STOP` ends a chain.
- Analysis from run-time outputs only: `$PY runs/stage4a/f_analyse.py RUN` (statistics from t_sat + 50 by default);
  curvy3d-format summary for build_registry.py / make_flux_table.py: `$PY runs/tools/flucs_summary_nc.py RUN`. Then `build_registry.py RUN/<id>_summary.nc ...` (the summary FILES: given the run folder it also lists every raw FLUCS .nc as ERROR).

## 7. Stage 4 production lanes (queue policy: keep the priority GPUs, 2026-11-16)
- Create: `$PY runs/stage4a/campaign.py lanes ROOT [--only P10B04,...] [--workers h200:5,a100:3,rtx:3]` -> ROOT/<run_id>/
  chains (auto_extend), ROOT/queue/todo/{T2,T1}/NN_<run_id> (longest first), ROOT/workers/W<stamp>-NN-<gpu>/; it prints
  one `queue.sh submit --gpu <type> <worker>` per worker (4+1 h200, 2+1 a100, 2+1 rtx: one spare per type stays pending).
- Each worker (lane_worker.sh) claims runs by atomic `mv` todo -> claimed, runs the chain to FINAL (extension rule
  applied in the chain: campaign.py assess --apply), then claims the next; exits when nothing eligible is left.
  rtx workers take only T1. Logs: worker run.log; per run chain.log, assess.log, FINAL, summary.log.
- Status: `ls ROOT/queue/{todo/*,claimed,done,failed}`; `cat ROOT/queue/claimed/*.owner` (worker, job id, node).
- Drain: `touch ROOT/queue/STOP_WORKERS` (workers exit after their current run). Restart: rm it, new `campaign.py lanes
  ROOT` (only adds worker folders; existing runs/entries are kept) and submit.
- A worker killed mid-run: its claim is adopted by the next worker once sacct reports the job ended; the chain resumes
  from the last validated state. failed/: inspect ROOT/<run_id>/chain.log, fix, `mv` the entry back to todo/<tier>/.
- NFS: an `mv` of a queue entry just after a worker on another node moved it can fail with "are the same file"
  (login-node cache); wait ~1 min and retry (`mv -n`).
- Summary with snapshot for a run you want to plot: `flucs_summary_nc.py ROOT/<run_id>` (state.nc is kept).

## 8. Repo copies of the project files (backup/visibility)
- Run `bash ~/flucs_work/flucs/zpinch_tools/sync.sh` before every commit (copies docs -> flucs/zpinch_docs/, scripts and
  verification texts from runs/ -> flucs/zpinch_tools/<same path>; never moves; refuses .nc/.png/run logs/> 1 MB).
  New scripts must be added to its TOOLS list. The docs' masters are in ~/flucs_work (incl. ANALYSIS.md since 2026-12-14).
- sync.sh copies runs/stage4a/campaign.py and chain_run.sh INTO the repo: on a branch whose tracked copies are newer
  than the live ones (e.g. subcrit-rules before its deployment) do not run it (it would revert them); deploy first
  (copy the tracked files to runs/stage4a/), then sync.

## 9. Subcritical tooling (flucs branch subcrit-tools; tasks/subcritical_tooling_claude_code_task.md)
Solver (ZPinchFourier):
```
[init]  method = "kick"; energy = E; kperp_max = 3.0; kz_max = 2.0; partition = [0.25, 0.25, 0.25, 0.25]
        rand_seed = 257; streamer_amp = 0.0; streamer_upar_ratio = 0.0
[restart]  scale_fields = [s_Phi, s_Psi, s_dBpar, s_upar]     # default [1, 1, 1, 1]; applied after reading the state
```
- kick: solved modes with 0 < k_perp <= kperp_max, |k_z| <= kz_max, the mean line k_x = k_z = 0 excluded; random phases;
  equal ENERGY per mode in each field (|Phi_k|, |Psi_k| ~ 1/k_perp, |dBpar_k|, |upar_k| flat); k_y = 0 plane exactly
  Hermitian; each field rescaled to partition[i] x E (energy-diagnostic E: w = 2 for k_y > 0, c = 1 + 1/kb on dBpar).
  Streamer seed (added on top): Psi(k_y = 1) = A/2 (dBx = -d_y Psibar = A sin y), upar(k_y = 1) = -i R A/2 (upar = R dBx).
- `kick_nz = N` (default 0 = the run's nz; 2026-12-18): the kick is drawn, symmetrised and normalised on the grid with
  nz = N <= nz (same nx, ny) and zero-padded in k_z. The phases are drawn in the grid's shape, so without it T1 and T2 kicks
  with one seed are different realisations; with `kick_nz = 256` the T2 kick is bit for bit the T1 kick. `make --kick-nz 256`.
- A restart on another grid copies the common modes and zeroes the others: a T2 continuation of a T1 donor is the T1 state
  zero-padded in k_z (`make --tier T2 --ic continuation --donor <T1 run>`; test 7).
- Every restart logs the per-field energies of the state as read (after mode copy onto the new grid):
  "Restart state: E parts ..." or "Restart scale_fields = [...]: E parts ... -> ...".
Campaign (zpinch_tools/stage4a/campaign.py; all new behaviour keyed on point.json "ic" / "mode": "subcrit" / "line"):
```
C=campaign.py; $PY $C e-ref runs/prod4/P04B09-T2-k8            # <E>, <E_turb> over the statistics window (E_ref)
$PY $C make ROOT/K-P04B05-E1-T1 --kP 0.8 --kb 0.2 --tier T1 --mode subcrit --ic kick --kick-energy E --auto-extend --enqueue
$PY $C make ROOT/KS-P04B05-T1 ... --ic kick+streamer --kick-energy E [--streamer 1.2,9]
$PY $C make ROOT/S-... ... --ic scaled --donor RUN --scale 1,1,0.5,0.5     (or --ic continuation --donor RUN)
$PY $C line-make ROOT L04 --kP 0.8 --donor runs/prod4/P04B09-T2-k8 --kb-list 0.5657,0.4,... --tier T1
$PY $C workers ROOT --workers h200:2,a100:1 [--camp PATH]    # worker folders; prints the queue.sh commands
```
- `--donor RUN`: copies RUN's final validated state (last SEG_OK segment) to RUN_NEW/donor_state.nc; the first segment
  has restart_from = "../donor_state.nc", reset_time = true (time from 0) and scale_fields if --scale. chain_run.sh
  validates a donor start without the grid check (T2 donor -> T1: FLUCS copies the common modes, ~0.4 % of E lost).
- point.json `ic` = {type, kick options, donor {run_id, run, state_src, t_state, final, parameters}, scale_fields};
  `mode` "subcrit", `decay_check` true, `subcrit` = {t_init 1500, t_stat 1000, t_stat_max 4000, ext 500, t_stat_min
  500 (kicks) / 300 (continuation)}; `e_ref` = {value 238.4293, error, run P04B09-T2-k8, window [120, 1700], e_turb,
  definition} (campaign.E_REF: <E> over the reference run's statistics window; kicks also record ic.kick.energy_over_e_ref);
  `line` for line members. After FINAL: `outcome` = {verdict saturated | decayed | decaying | not saturated (cap) |
  runaway, t_end, t_decay (+ rate), window, Q_over_QMHD [mean, err], dbx_max [mean, err] (max_y dBx), n =
  round(<max_y dBx>), frac_near_n (|max_y dBx - n| < 0.25), trend500, e_turb0, t_ref, e_turb_ref, e_turb_end, dbx_end,
  fossil_streamer, fossil_hold (decayed), streamer_trend}. streamer_trend (no rule uses it): slope / block-bootstrap
  sigma of ln |dBx_ky1|^2 (line_y coefficient |ky Psi_1|^2) and its mean over the statistics window ("stat") and the
  last 500 ("last"): near the edge streamer and turbulence decay together on ~1e4 R/vA (curvy3d kP 0.8, kb 0.0063),
  far beyond the cap, so such members end "saturated" or "cap"; the trend shows slow decays in point.json.
- E_turb = E (energy diagnostic, output.0d) - E_line (k_x = k_z = 0 line from zp_profiles line_y, output.1d);
  max_y dBx from line_y (mean_profiles). Decay checks after every segment (chain_run.sh -> `campaign.py check-decay`):
  reference energy E_turb(T_REF = 50) (after the fast initial adjustment; an E_ref kick loses ~96 % of E to
  hyperdissipation within 5 R/vA: runs/review/subcrit_kick_budget.txt);
  * decayed: t >= 300; over the last 200: slope of ln E_turb < 0 and E_turb(t) < 1e-3 E_turb(50). No max_y dBx
    condition (2026-12-07): the mean line (k_x = k_z = 0) has k_par = 0 and hyperviscous damping ~4e-11 at k_y = 1, so a
    streamer stays frozen when the turbulence dies (line members, <max_y dBx> ~3.7, and kick + streamer runs could
    never be "decayed"). outcome records dbx_end (max_y dBx at the last record) and fossil_streamer (decayed and
    dbx_end >= 0.5). Fossil hold (2026-12-08, FOSSIL_HOLD = 300): a streamer without turbulence is not stationary
    (d upar/dt contains kb kP dBx) and the turbulence may return, so if max_y dBx >= 0.5 at the current record,
    "decayed" fires only if the decayed condition (slope < 0, ratio < 1e-3) also held at the last record at or before
    t - 300 (recomputed, no state). EARLY_STOP then reads "... decayed t=T fossil_hold=300 also_decayed_at=T-300";
    outcome.fossil_hold = {hold, applied, t_also_decayed}. A frozen streamer with E_turb = 200 exp(-0.03 t) is
    decayed at 600 (300 without the streamer), with rate 0.01 at 1100; a revival (E_turb back by 450) never;
  * decaying: t >= 500; over [max(t - 500, 50), t]: slope of ln E_turb < 0 at > 3 sigma, rate -slope >= ln 2 / 500
    (DECAYING_MIN_RATE) and max_y dBx < 0.5 throughout; sigma = moving-block bootstrap of the OLS residuals (blocks
    50 R/vA, 2000 resamples, fixed seed). Calibration (subcrit_t3_rules.py): sigma_boot is 13-32 % low on synthetic
    white / AR(1) noise (few blocks per window), so the 3 sigma test alone is not conservative. What excludes the
    saturated prod4 runs (subcrit_realdata_decaying.txt: 0 false "decaying"): for the runs without a streamer
    (P08B06, P09B03, P10B00) the minimum rate; for the streamer runs (P04B09, P00B11) the dBx guard. With the guard
    off, P04B09 would be "decaying" at t = 1600 even with persistence (rates 4.4e-3 and 3.0e-3 at 1500 / 1600, above
    ln 2 / 500), P00B11 at one check (700). The dBx guard therefore stays in "decaying" (and in the cap rule).
    Persistence: "decaying" fires only if it also held at the previous check (end of the previous validated segment,
    SEG_OK time; recomputed from the same data, no state kept): with 100-R/vA segments the earliest "decaying" is at
    t = 600; a transient dip decaying at one check only never fires. "decayed" fires at once. assess.log notes a
    one-check "decaying" as "needs two consecutive".
  Either -> EARLY_STOP "tEEEE decayed|decaying t=... [rate=...]" -> assess: FINAL with that outcome. assess (subcrit)
  never extends a run with a decay trend, and starts statistics at max(t_sat + 50, t_stat_min).
- Lines: ROOT/lines/LINE.json (points, history, phase scan|bisect, bracket, edge, status). The lane worker calls
  `line-advance ROOT LINE` after a member's FINAL: saturated -> next kappa_beta from its final state; "not saturated
  (cap)" advances only without a significant negative E_turb trend over the last 500 and with <max_y dBx> >= 0.5,
  otherwise "paused: needs Will"; decayed/decaying -> edge, then 2 bisection levels at the geometric mean of the bracket,
  each from the last saturated state; then "done". Run ids L04-B07-T1, bisection L04-B07.5-T1 / L04-B07.25-T1
  (scan index m), kicks K-P04B05-E1-T1 / -E03-, streamer KS-P04B05-T1, scaled S-...; queue entries rank 00 (lines) / 10.
- Copies: the chains call CAMPAIGN_PY (lane.cfg CAMP) or runs/stage4a/campaign.py. Sync runs/stage4a/{campaign.py,
  chain_run.sh,lane_worker.sh} FROM the tracked copies before production; sync.sh copies the other way (it would revert).
- Tests: runs/review/subcrit_t{1..5}_*.py, subcrit_t3_rules.py, subcrit_realdata_decaying.py, subcrit_truncation.py,
  subcrit_kick_budget.py (copies in zpinch_tools/subcrit/); outputs in runs/subcrit_test/, runs/subcrit_speed*/,
  full suite (one job, commit hash in every result) in runs/subcrit_suite_<hash>/.

## 9a. Subcritical rules "stationarity-3" (2026-12-18; flucs branch pilot-fixes; tasks/stageA_fixes_and_subcrit_rules_task.md, subcrit_rules_fix2_task.md, pilot_fixes_and_round2_task.md)
"stationarity-3" = "stationarity-2" (2026-12-15, the pilot to 1e4) + new decay rules + a drift guard:
- **Decay** (campaign.DECAY_RULES, frozen in point.json `subcrit.decay`; runs without that entry keep the §9 rules), with
  E_nz = E_turb - E_xline (E_xline = the k_y = k_z = 0 modes, Stage A's definition: one box-scale dBpar(x) mode there is undamped):
  (1) the §9 "decayed" rule reads E_nz, not E_turb; (2) late-decay test at every check with t >= 500 over the last 300: |mean Q| <
  1e-2 x its largest 300-mean so far AND mean E_nz < 1e-2 x its largest so far (windows ending at the checks from 500 on) AND max_y
  dBx < 0.5 throughout -> "decayed" at once; with a streamer (dBx >= 0.5) the first two must also have held 300 earlier (fossil
  hold). EARLY_STOP then ends in "rule=late". "decaying" is unchanged. assess.log prints both ratios at every check.
- Outcome of a decayed run: `t_decay`, `decay_rule` (ratio | late), `decay_rules`, n = null (no level; never 0), no frac_near_n,
  Q_over_QMHD / dbx_max of the dead end state, `transient` = the plateau it left {level, dbx_max, Q_over_QMHD, window,
  decline_from, collapse_from} (constant - slow decline - collapse fit to ln Q from t = 500).
- **Drift guard**: a drift test also fails if |change of the half means| > 50 % of the window mean (Q, max_y dBx), whatever z; not
  applied where the mean is below 1e-4 (Q/Q_MHD) or 0.05 (dBx). Warning, no failure: all three MSER points at their cap.
- `campaign.py recheck-decay RUN [RUN ...] [--apply]`: these decay rules on FINAL runs (dry run by default). A run they call decayed
  gets that outcome; the old outcome and FINAL text go to `history` (action "recheck-decay"). Such a run is not reopened without --force.
- `make` / `line-make`: `--cap C` (end of the automatic extensions; with C < 1e4 the first assessment is at C) and `--dry-run`.
- A line may run up or down in kappa_beta (order of --kb-list). Each member starts from the donor's last validated state at the
  moment it is made, so the donor should be FINAL at its full length (L04's members started from t ~ 1500 states: the donors ended
  there then). make prints the state, its time and whether the donor is FINAL. `--bisect-depth 0`: no bisection after a decay.
- Tests (CPU): `zpinch_tools/subcrit/subcrit_t7_ic.py WORK` (kick_nz, T1 -> T2 restart), `subcrit_t8_decay.py WORK` (the rest), in a
  mirror HOME (below).

The rest of this section: rules of 2026-12-14/15, still valid except for the names.
Rules agreed with Will 2026-12-14, switch test revised 2026-12-15 ("stationarity-1" was never used by a run); code `runs/tools/stationarity.py` (repo `zpinch_tools/tools/`), shared with
zp_analysis A8 (ANALYSIS.md §4a). New subcritical runs (`make --mode subcrit`, line members) and reopened runs carry
point.json `subcrit` = {rules "stationarity-3 (2026-12-18)", t_init 1e4, ext 2000, cap 3e4 (or `--cap`), decay,
t_stat_min, params (stationarity.RULES frozen at make / reopen; assess and A8 use these, not today's defaults)}; runs without `subcrit.rules` keep the §9 rules. prod4 unchanged.
- After every segment: check-decay (decayed / decaying -> EARLY_STOP -> FINAL with that outcome).
- When the segments are done (chain_run.sh -> `assess --apply`): t_end < t_init -> EXTEND to t_init. Otherwise
  `stationarity.assess_subcrit`: window start t_w = max(t_stat_min, MSER points of Q/Q_MHD, max_y dBx, ln|c_1(B)|^2;
  zr.mser_truncation on 50-R/vA block means from t_stat_min); window [t_w, t_end]; tests: length >= 3000; length >= 20
  tau_int (max of Q and |c_1|^2, A7 estimator; undefined fails); halves drift (zr.drift_z, 0.1 grid) Q |z| <= 3 or
  |rel| <= 10 %, max_y dBx |z| <= 3 or |change| <= 0.05; switches: zig-zag legs > 0.75 of the 50-R/vA running median of
  max_y dBx, counted only if it stays beyond 0.75 from the last turning point for >= 100 R/vA (min_dwell; the level of a
  turning point = the furthest one held >= 50, turn_hold); >= 2 legs = intermittent -> >= 10 needed (one leg = drift or
  transition: the drift tests). All pass -> FINAL "saturated" (outcome window = [t_w, t_end]); else EXTEND by 2000
  (from the last segment's nominal end); a run whose last segment ends at its cap is assessed once and is FINAL, "saturated" or "not
  settled (cap)" (outcome.open_reasons = failing tests), never extended. outcome.stationarity = the whole assessment (window, tests, MSER points, quarter means, shape trend, why).
  Line members: "not settled (cap)" advances like "not saturated (cap)" (_cap_may_advance).
- Segment names: t10000 and later have 5 digits; campaign.seg_names, chain_run.sh, flucs_summary_nc.py and zp_analysis
  read them in numeric order (4-digit behaviour unchanged).
- Reopen a FINAL subcritical run under the current rules:
```
C=~/flucs_work/runs/stage4a/campaign.py      # after deployment (tracked copy -> runs/stage4a)
$PY $C reopen ROOT/RUN [ROOT/RUN2 ...] --t-end 10000 --cap 10000 --dry-run   # plan, current data, disk projection
$PY $C reopen ROOT/RUN [ROOT/RUN2 ...] --t-end 10000 --cap 10000 [--queue-rank NN]   # todo ranks NN, NN+1, ... in order
$PY $C reopen ROOT/RUN --cap 14000        # a run FINAL "not settled (cap)": one +2000 step, then automatic up to 14000
```
  --cap C = end of the automatic extensions (default 3e4; refused below the new t_end), in subcrit.cap and params.cap. A
  queued run: an explicit other --cap is applied. All runs of a command are checked first: one refusal, nothing is done.
  Disk check (once per command, also in the dry run; needs ~2 min): `du -s` of the home folder + the growth of these runs
  up to their caps (measured size of their last 5 segments) + the same for every run in todo / claimed of this and the
  neighbouring campaign folders, against DISK_QUOTA_GB (150; GB = GiB as `du -h`) with DISK_RESERVE_GB (5) to spare; does
  not fit, or du fails / exceeds DISK_DU_TIMEOUT (900 s) -> refused unless --force. All three are environment variables.
  Extensions inside a chain do not check the disk: the cap bounds them. `make` / line-advance do not check either.
  point.json: the old outcome, FINAL text, EARLY_STOP text, subcrit entry, rules versions, date, rank and the archived
  queue entry go into `history` (action "reopen"); outcome removed; subcrit = the current rules (t_stat_min kept);
  segments added up to T from the last validated state (its state.nc); run.sh refreshed; FINAL (and with --force
  EARLY_STOP) renamed *.reopened-<timestamp>; queue done/ (failed/) entry moved to queue/history/; todo entry written;
  assess.log line. Refused: not subcritical, claimed by a worker, no FINAL (not yet reopened), a started but not
  validated segment, EARLY_STOP decayed / decaying / runaway (unless --force). Idempotent: a second call with the same
  or a smaller T does nothing (or only completes missing segments / todo entry); after the reopened run is FINAL again
  the same T is still a no-op; a reopen interrupted half-way is completed by the same command. A reopened line member never advances its line (line-advance prints and returns);
  line-advance never makes a point that exists (folder, line history / points, queue entry): the line pauses instead.
- Tests (CPU): `runs/review/subcrit_t6_stationarity.py WORK` (rules through assess on synthetic 1e4 runs, reopen on
  tiny-grid FINAL runs, verdict under shortened rules CAMPAIGN_TEST_STAT="T_INIT,EXT,CAP,MIN_WINDOW,BLOCK[,N_TAU]",
  line safety, --cap, disk check with CAMPAIGN_TEST_DU = a fake du), `runs/tools/stationarity.py --selftest`, zp_analysis `tests/test_stationarity.py`; test 3 (old rules)
  and test 5 (prod4 make / lanes byte-identical) unchanged.
  Tests of tracked copies not deployed yet: HOME=$(bash zpinch_tools/subcrit/subcrit_mirror_home.sh DIR) (links to the
  real tree, with the tracked stage4a / tools files in place of the live ones).
- Cost / disk of the pilot reopen: `runs/review/stageA_fixes/pilot_cost_disk.py` (-> pilot_cost_disk.txt); makespan for
  h200:3, a100:1, worker order, switch table, dry run and Will's commands: `runs/review/subcrit_fix2/`.
