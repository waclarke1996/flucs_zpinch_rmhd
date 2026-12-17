# zp_analysis: analysis of the FLUCS Z-pinch runs (Stage A)

Code: `zpinch_tools/analysis/` (package `zp_analysis/`, script `zp_report.py`, `tests/`), branch `analysis`. One copy, in
the repo, run from the repo. This document: master `~/flucs_work/ANALYSIS.md`, copied to `zpinch_docs/` by `sync.sh`.
Tasks: `~/flucs_work/tasks/analysis_claude_code_task.md`, `stageA_fixes_and_subcrit_rules_task.md` (review fixes, A8).
Definitions version `A.2 (2026-12-14)` (`zp_analysis.DEFS_VERSION`, in every cache key and numbers.json; A.2: A6 error
blocks, streamer_trend_stat interval, A8). Shared with campaign.py: `runs/tools/stationarity.py` (repo copy
`zpinch_tools/tools/`): the A7 memory-time estimator and the subcritical stationarity rules (A8, §4a).
Stages B and C are specified at the end and not implemented.

## 1. Usage

```bash
cd ~/flucs_work/flucs/zpinch_tools/analysis
PY=~/flucs_work/.venv/bin/python
$PY zp_report.py ~/flucs_work/runs/subcrit_pilot            # every run + _campaign/
$PY zp_report.py ~/flucs_work/runs/prod4 --jobs 4
$PY zp_report.py ~/flucs_work/runs/subcrit_pilot/L04-B05-T1  # one run (no campaign outputs)
#   --runs L04,K-P04     only runs whose id starts with one of these prefixes
#   --what runs|campaign per-run outputs and/or campaign outputs (default both)
#   --window t0,t1       override every run's statistics window (recorded as "--window override"; clipped to the data)
#   --include-running    also read the running segment (no SEG_OK); dropped with a note if unreadable (mid-write)
#   --force              ignore the cache;  --pdf  also PDF figures;  --out DIR (default ~/flucs_work/runs/analysis)
#   --stage A            only Stage A exists
```
CPU, login node. Full pass (2026-12-11, 4 jobs, cache cold): prod4 52 runs 5.4 min, max RSS 0.36 GB; subcrit_pilot
14 runs 1.6 min, 0.58 GB. With a warm cache a rerun only redraws (prod4 ~2 min). Never writes inside a campaign root.

Tests (write only under `~/flucs_work/runs/analysis/`):
```bash
$PY tests/test_synthetic.py     # §5.1 known answers on synthetic run trees (runs/analysis/_tests, rebuilt each time)
$PY tests/test_mirror.py        # mirrored definitions == campaign.subcrit_series / log_trend, bit for bit, real runs
$PY tests/test_alignment.py     # §5.4 streamer-frame alignment invariant under known shifts (real runs)
$PY tests/test_regression.py    # §5.2 / §5.3 numbers.json vs point.json outcome, f_analyse, assess.log, flux_table
bash ~/flucs_work/runs/analysis/_regression/f_analyse/make_refs.sh   # (once) f_analyse.py references for prod4
```

## 2. Output layout

```
runs/analysis/<campaign>/<run_id>/
    numbers.json        every scalar: {value, error, window, unit, source, ...}; plus A1 (identifiers, provenance,
                        point.json outcome verbatim, assess.log last verdict, decay checks, inventory notes)
    README.txt          command, date, analysis git, flucs src git, the run's flucs git(s), definitions version,
                        window and its source, md5 of every imported project file, files read (size, mtime), figures
    figs/<name>.png (+ <name>.csv: the plotted arrays; blank-padded columns)
        A2_history_0d       Q/Q_MHD on a log axis (values <= 0 masked, count in the legend; prod4: two-state labels
                            shaded), E, E(k_x=0), dt and dt_min, E_ky0kz0/E, E_kx0/E. Grey: statistics window; green band
                            along the top + dashed line: the A8 window (subcritical rules), also in A2_history_1d
        A2_history_1d       max_y dB_x and -min_y dB_x with integer lines; E, E_line, E_turb, E_xline; E_turb/E_turb(50)
                            with the assess.log decay-check times
        A2_harmonics_phase  2|c_k| (k = 1..4) of dB_x and u_par; phi_1(t); |c_1(u_par)/c_1(dB_x)| and its phase
        A4_histograms       pdfs of max_y dB_x and -min_y dB_x on the window (integers marked, fractions within 0.25),
                            joint pdf
        A5_streamer_phase   phi_1 with drift; MSD vs lag (raw and drift-removed, 2 D lag); increment pdfs over 5 and 25
        A6_profiles         streamer-frame (+- block s.e.) and lab-frame window averages of dB_x, u_par, Phi, Psi, dB_par;
                            terraces shaded; half-period residual R(y)
        A6_blocks           streamer-frame <dB_x> per block (4); sqrt(a_k^2 + b_k^2) per block; k_y = 2 coherence per block
        A7_memory           autocorrelation of |c_k(dB_x)|^2, k = 1..4, with tau_int and tau_1/e
    data/A1_inventory.csv   per segment: SEG_OK time, flucs git, 0d / 1d records (after de-dup), duplicates, t range, files
    data/A6_terraces.csv, data/A6_blocks.csv
    cache/stageA.npz        derived series; key = (path, size, mtime) of every file read + window option + include_running
                            + DEFS_VERSION + md5 of every code file (zp_analysis/*.py, campaign, f_analyse, two_state,
                            zpinch_runtools, stationarity, readers: env.code_md5s); recomputed when any changes
runs/analysis/<campaign>/_campaign/
    summary.csv             one row per run: A1 identifiers, window, verdict, A3-A7 scalars (incl. outcome streamer_trend),
                            A6 error block length / number of blocks / few_blocks flag, A8 (a8_verdict, a8_settled,
                            a8_rules, a8_rules_source, a8_window0/1, a8_failing, a8_tau, a8_n_tau, drift z / change, switches, MSER points)
    flux_table_stageA.csv   prod4-type runs: make_flux_table.py's columns (Q_tot = Q/Q_MHD x Q_MHD, Q_MHD = (2 kb kP)^1.5;
                            window = the assess window, not make_flux_table's MSER window) + two-state columns
                            runs with outcome "decayed": n, frac_near_n, a8_settled empty, a8_verdict "n/a: decayed at t = ...";
                            t_decay, decay_rule, transient_level / _dbx_max / _Q / _t0 / _t1 = the plateau they left
                            (Q, dbx_max and all window numbers are those of the dead end state)
    figs/C1_dbx_vs_kb       <max_y dB_x> (+- error) and n vs kappa_beta per kappa_P; marker = origin (line / kick E1 /
                            kick E0.3 / prod4); arrows along each line (ROOT/lines/*.json order, donor first);
                            in C1-C4 T1 markers filled, T2 open (legend entries "T1 (filled)", "T2 (open)")
    figs/C2_Q_vs_kb_by_n, C3_Q_vs_dbx, C4_memory_residual_vs_kb (k_y = 2 tau_int and rms residual; colour = kappa_P)
    Decayed runs are crosses on the lower edge of C1-C4 (legend "decayed"; T1 filled, T2 thin), never n = 0 points; the
    arrows of C1 leave them out; they are in every figure's csv (column verdict).
    Figures also show runs of other analysed campaigns at the same kappa_P (e.g. prod4 P04 in subcrit_pilot's C1).
runs/analysis/_regression/  f_analyse references (symlinked copies of prod4 runs + analysis.txt), regression.txt
```
Footer stamp of every figure: run id, window, flucs git of the run, analysis git, date.

## 3. Reading and conventions

- Segments `RUN/tNNNN/`; default only those with `SEG_OK` (as `campaign.subcrit_series` / `assess`). Readers only:
  `load_diag`, `mean_profiles` (`flucs...zpinch_readers`), which drop duplicate records (DIAGNOSTICS §1, §16.7);
  series sorted by time (stable argsort, as `subcrit_series`). The per-record `dt` is a group variable, read with netCDF4
  exactly as `f_analyse.py` does, de-duplicated with the readers' `duplicate_mask`.
- Imports (never edited): `runs/stage4a/campaign.py` (the live copy; README.txt records its md5 and whether it equals
  `zpinch_tools/stage4a/campaign.py`), `runs/stage4a/f_analyse.py`, `runs/tools/two_state.py`,
  `reference/curvy3d/zpinch_runtools.py`, `runs/tools/stationarity.py`, with campaign.py's own `_imports()` path set-up.
- Segment names `tNNNN` and `tNNNNN` (t10000 and later: reopened subcritical runs), read in numeric order.
- A zp_scalars group or dt series that cannot be aligned with the energy records is omitted / NaN with an inventory
  note (README.txt notes, numbers.json A1.notes).
- Normalisation: FLUCS box averages (DIAGNOSTICS §0), main.tex §2 units; no curvy3d factor anywhere in Stage A.
- Line coefficients (DIAGNOSTICS §8): `line_y[t, f, k]` = X_f(0, k_y, 0); fbar(y) = X(0) + 2 Re Σ_{k_y>0} X e^{i k_y y}.
  **B(y, t) = dBbar_x = −∂_yΨbar, c_k(B) = −i k Ψ_k**; the k-th harmonic is 2|c_k| cos(k y + arg c_k).
- **Statistics grid** (outcome / assess convention): tg = arange(t0, t1 + 1e-9, 0.1); every series linearly interpolated
  onto it; mean ± error = `zpinch_runtools.mean_and_error` (Sokal tau_int).
- **Windows.** Subcritical: point.json `outcome.window` (campaign.outcome). prod4: the assess rule, t_sat =
  `f_analyse.t_saturation`, t_s = ceil((t_sat + campaign.T0_OFFSET)/10)·10, t_end = last 0d time (= f_analyse
  `--t0 auto`). Subcritical without an outcome yet (running): max(t_stat_min, t_end − 500), flagged in window_source.
  `--window` overrides (recorded). A window reaching beyond the data is clipped to it, with a note (never extrapolated).

## 4. Definitions (Stage A)

| quantity | definition | source / mirror |
|---|---|---|
| E_line | Σ_{k_y>0} [k_y²(\|Φ\|²+\|Ψ\|²) + c\|δB∥\|² + \|u∥\|²], c = 1 + 1/κ_β | `campaign.subcrit_series` (bit-identical, test_mirror) |
| E_turb | E (0d, interpolated to the 1d times) − E_line | `subcrit_series` (bit-identical) |
| E_xline | ½ Σ_{k_x≠0, both signs} [k_x²(\|Φ\|²+\|Ψ\|²) + c\|δB∥\|² + \|u∥\|²] (k_y = k_z = 0, w = 1); part of E_turb | DIAGNOSTICS §0 |
| max_y B, −min_y B | extrema of `mean_profiles` dBx_y on the run's ny grid | `subcrit_series` dbx (bit-identical) |
| \|c_1(B)\|² | \|k_y Ψ_{k_y=1}\|² | `subcrit_series` dbx1sq (bit-identical) |
| 2\|c_k\| | real-space amplitude of the k_y = k harmonic of B or u∥, k = 1..4 (series kept for k ≤ 8, all fields) | outcome.streamer_trend definition |
| φ₁(t) | arg c_1(B), `np.unwrap` along the records; `phase_slip_risk` = records with \|c_1\| < 0.1 median | — |
| ratio | c_1(u∥)/c_1(B): mean \|·\| and mean phase (wrapped about its circular window mean) on the grid | — |
| Q/Q_MHD, Q_es, Q_em | energy `Q_over_QMHD`, zp_scalars `Q_es/em_over_QMHD`, grid, mean_and_error; drift_z = `zr.drift_z` | assess / outcome / f_analyse |
| <max_y dBx>, n, frac_near_n | grid mean ± error; n = round(mean); fraction of grid points with \|max_y B − n\| < 0.25 | `campaign.outcome` (to round-off) |
| streamer_trend stat / last, trend500 | `campaign.log_trend` of \|c_1(B)\|² (stat: over the statistics window [w0, w1]; last: max(t_end − 500, 50) to t_end) and of E_turb | outcome (called, not mirrored; = outcome for subcritical runs, whose w1 = t_end) |
| E_turb_ref | E_turb at t = 50 | `campaign.e_turb_ref` (called) |
| two-state (prod4) | `two_state.classify(tg, Q, 1.5, 0.8)` on the window grid; f_high, T_H, T_L, f_cls, Q_H, Q_L, E_H, E_L, kx0/E, switches, residences as `two_state.stats` | two_state (its own `stats` line stored and compared) |
| A4 | pdfs (bin 0.05) on the grid of max_y B and −min_y B; fraction within ±0.25 of every integer; joint pdf | outcome frac_near_n convention |
| A5 drift | mean of the record increments of φ₁ / dt, error `mean_and_error` of the increments (an OLS slope + block bootstrap of residuals under-estimates it ~10x for a diffusive phase: found by test_synthetic S1) | — |
| A5 MSD, D | MSD(lag) of φ₁ and of φ₁ − drift·t; D from MSD_detrended = 2 D lag (least squares through 0, lags 1..25 R/v_A); `msd_exponent` = log-log slope there (1 = diffusive) | — |
| A5 increments | overlapping φ₁(t + L) − φ₁(t), L = 5, 25: rms and pdf; kyenv windows [25j, 25(j+1)] inside the window: fraction with \|end − start\| > 0.3 rad (`phase_frac_jump25`) and with max − min > 0.3 rad (`phase_frac_spread25`) | D1a kyenv save_time 25 |
| A6 alignment | every record shifted by δ = −π/2 − φ₁(t): c_k → c_k e^{ikδ} (all fields), so its k_y = 1 part of B is +2\|c_1\| sin y | test_alignment (≤ 1e-13) |
| A6 profiles | streamer-frame and lab-frame record averages over the window (all four fields and B); s.e. per y from non-overlapping block means, block = max(50, 2 τ_int(\|c_1(B)\|²)) R/v_A (A7 estimator over the window; a quarter of the window if τ_int is undefined); `A6_se_block` {value, n_blocks, tau_int_c1, few_blocks = n_blocks < 10} | — |
| a_k, b_k | ⟨B⟩(y) = Σ a_k cos ky + b_k sin ky: a_k = 2 Re c_k, b_k = −2 Im c_k, k = 1..8 (B and u∥), s.e. from the same blocks (n_blocks, few_blocks recorded) | — |
| residual | R(y) = ⟨B⟩(y) + ⟨B⟩(y + L_y/2) (= 2 × even-k_y part); rms(R)/rms(⟨B⟩) | — |
| even share | Σ_{k even}\|c_k\|² / Σ_{k>0}\|c_k\|² of ⟨B⟩ (streamer frame; also lab frame) | — |
| terraces | contiguous regions (periodic) with \|∂_y⟨B⟩\| < 0.1 max\|∂_y⟨B⟩\| on a 1024-point spectral grid: centre, width, mean / min / max ⟨B⟩; zero crossings of ⟨B⟩ with ∂_y⟨B⟩ there | — |
| blocks | 4 equal blocks of the window: residual ratio, even share, amplitudes k = 1..8, terraces, k_y = 2 coherence streamer frame \|⟨c_2 e^{−2iφ₁}⟩\|²/⟨\|c_2\|²⟩ and lab frame \|⟨c_2⟩\|²/⟨\|c_2\|²⟩ | — |
| A7 | for \|c_k(B)\|², k = 1..4, native 1d records in the window: ρ(s) of the mean-subtracted series (FFT, biased, as zr); τ_1/e (linear interpolation), τ_int = ∫₀^{T*} ρ ds (trapezoid), T* = first zero of ρ; `short_window` if T_window < 20 τ_int | `stationarity.memory_times` (single implementation, also used by the subcritical rules) |
| A8 | subcritical runs: `stationarity.assess_subcrit` on all the run's records (§4a): window, settled / not settled with the failing tests, MSER points, τ_int (Q, \|c_1\|²), window / τ_int, halves drift z of Q and max_y B, switches, quarter means ± errors of Q and max_y B (A8 window and statistics window), shape trend; prod4: "n/a" | campaign.py subcritical assess (same function) |

## 4a. A8: subcritical stationarity rules (`runs/tools/stationarity.py`, RULES_VERSION "stationarity-3 (2026-12-18)")

Agreed with Will 2026-12-14; the same function decides the subcritical campaign's extensions (RUNNING_FLUCS.md §9a).
Series: Q/Q_MHD (0d), max_y B and \|c_1(B)\|² (1d). Window [t_w, t_end]: t_w = the latest of t_stat_min and the MSER
truncation points (`zpinch_runtools.mser_truncation`, MSER-b, the prod4 flux table's code; block means of 50 R/v_A of the
records from t_stat_min on; capped at half that series, cap flagged) of Q, max_y B and ln\|c_1(B)\|² (floored at 1e-6 ×
median). Tests, all needed for "settled": length ≥ 3000 R/v_A; length ≥ 20 τ_int, τ_int = max over Q and \|c_1\|² (A7
estimator; undefined fails); halves (`zr.drift_z` on the 0.1 grid) Q: \|z\| ≤ 3 or \|rel\| ≤ 10 %, max_y B: \|z\| ≤ 3 or
\|change\| ≤ 0.05; switches: running median of max_y B over 50 R/v_A (records, centred), zig-zag legs > 0.75 between
turning points, counted only if the median stays > 0.75 from the last turning point for ≥ 100 R/v_A (`min_dwell`; a turning
point's level = the furthest one held ≥ 50 R/v_A, `turn_hold`); ≥ 2 legs = intermittent, then ≥ 10 needed; a single leg is
a drift or a transition (drift tests). Faster swings are not switches. ("stationarity-1": > 0.5, no dwell, 1 leg enough.)
Drift guard ("stationarity-3"): both drift tests also fail if \|change of the half means\| > 0.5 × \|window mean\|, whatever z (a
decay inside the window inflates the error of its first half); skipped where the mean is below 1e-4 (Q/Q_MHD) or 0.05 (max_y B).
Warning without failure (A8 `warnings`): all three MSER points at their cap. Runs frozen under "-1" / "-2" have no guard.
Rules used: the ones frozen into the run (point.json `subcrit.params`, named `subcrit.rules`), else the module's defaults;
numbers.json A8 `rules_version`, `rules` (all values) and `rules_source`, README.txt and summary.csv (a8_rules,
a8_rules_source) say which. Reported only: quarter means, shape trend (halves z of
\|c_1\|² and \|c_3\|/\|c_1\|). Self-test: `python runs/tools/stationarity.py --selftest`.

## 5. Verification (2026-12-11, analysis @ branch `analysis`)

test_synthetic 73 PASS 0 FAIL (amplitudes, ratios, E_line, E_xline, E_turb exact; aligned a_k, b_k ≤ 5e-14; terraces vs
an independent analytic calculation; coherence exact; drift / D / increments / jump fraction within statistics; OU
memory time 5 → 5.1 / 5.4; two-state T_H, T_L, f_high, Q_H, Q_L, switches, residences exact; prod4 window; duplicate,
missing file, running segment cut mid-file, continuation offset, window override / clipping, cache hit / invalidation).
test_mirror 18/18 bit-identical; test_alignment 0 FAIL; regression: 14/14 subcritical outcomes ≤ 1.1e-15, 52/52 prod4
= f_analyse (two-state lines identical) and assess.log, 3/3 monitor4b/final, flux_table.csv on its own windows ≤ 3e-13.

2026-12-14 (DEFS A.2, review fixes + A8): test_synthetic 73 PASS 0 FAIL, test_mirror 18/18, test_alignment 0 FAIL,
regression 0 FAIL (subcritical and prod4), test_stationarity 14 PASS 0 FAIL (module self-test 10/10; through the pipeline:
5-digit segments t10000 read in order, plateau settled, ramp to 3000 -> window from 2800, slow drift fails drift_dbx,
two levels with 3 switches fail, with 26 pass; pipeline A8 == assess_subcrit on the series read back). Re-run of both
campaigns vs the A.1 numbers (`runs/review/stageA_fixes/compare_before_after.txt`): only the A6 errors changed (and
round-off 2e-16 in two leaves); subcritical B a_k/b_k errors x 1.0-4.8 (median per run; max 7.5), blocks 50-1480 R/v_A,
13/14 pilot runs < 10 blocks (flagged); prod4 unchanged except 6 runs with tau_int > 25 (x <= 1.7).

## 6. Adding a stage

A stage is a module `zp_analysis/stage_<x>.py` with `compute(run, opts)` (cached through `io.files_key` /
`io.cache_load` / `io.cache_save`, key including DEFS_VERSION), `numbers(D)` → (N, P) and `write(...)`; definitions go in
`defs.py` (formula, normalisation, source, units in the docstring), statistics in `stats.py`, plots in `figs.py` (arrays
in, PNG + CSV out, footer stamp). Import project functions rather than re-implementing them (if mirrored, add a test to
`test_mirror.py`). Register the stage in `zp_report.py` (`--stage`), its campaign columns in `campaign_report.row`, its
known-answer cases in `tests/synth.py` / `test_synthetic.py`, and bump DEFS_VERSION when a definition changes.

## 7. Stages B and C (specified, not implemented; after Will's go-ahead)

B (turbulence, resolution): zp_spectra 1D spectra (k⊥, k_x, k_y, k_z, Elsasser), zp_maps / zp_kxky maps, zp_kpar
(k∥(k⊥), χ), zp_scalars k_z bands; f_analyse.py's resolution / dissipation diagnostics imported (outer-third energy,
D_out(k⊥, k_z), k_d, k_z,rms vs k_z*, per-shell injection / dissipation, pass / fail); subcritical runs conditioned on the
statistics window instead of two-state labels; T1-vs-T2 pairs (first K-P04B05-E1-T1 vs -T2).
C (transfers, D1a closure): zp_kytransfer (mean-line k_y budgets, DIAGNOSTICS §10), zp_streamer_kzkx (§11), zp_shells (§12),
zp_slices; D1a closure tests from zp_envelopes (§11a) on windows Stage A shows stationary, each 25-R/v_A window shifted by
its mean φ₁ (phase spread reported): μ_κ(y) = k∥ flux_Psi/(k_x env_Psi), ω from env_Psi/env_Phi = k∥²/(μ² + ω²), measured
flux vs F(B) on ⟨B⟩(y), flank / plateau heat-flux contrast (formulas: D1a task file and DIAGNOSTICS §11a).
