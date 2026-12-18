# Subcritical pilot, round 2: analysis (18 Dec 2026)

Runs: `runs/subcrit_pilot` (17 runs, all FINAL, queue empty). Read-only: no run, point.json, FINAL, queue entry or campaign code was changed;
nothing submitted, reopened, made or relabelled. Code run from the worktree `~/flucs_work/flucs-dev` (branch `round2-analysis`, off zpinch
aec274d). Scripts: `zpinch_tools/review/round2/` (they reuse `pilot_1e4/levels.py` and `pilot_1e4/extend_odds.py` unchanged).
Units: t in R/v_A, Q = Q/Q_MHD, dBx = δB̄_x of the mean line, c_k = its k_y = k coefficient (amplitude 2|c_k|). Errors: zpinch_runtools.mean_and_error.

## Main results

1. **κ_β = 0.2828 has two long-lived states.** U04-B06 (from L04-B05's n = 2 state) stays at n = 2 for 1e4: Q 0.507, ⟨max dBx⟩ 2.23. L04-B06
   (from above) stays at n = 4: Q 1.25, 3.90. Neither run changes level. U04-B06 is "near n" only 59 % of the time because its mean sits 0.23
   above 2: the other 41 % is in [2.25, 2.75), never near 3 (section 3.4).
2. **Same kick field on T1 and T2 → same state.** The padded kick matches the T1 kick to every logged digit. The runs separate during
   the first R/v_A (the kick's energy cascades to the grid scale). Both then end at n = 2 with the same values within 1.1σ over [3700, 5000].
   The earlier T2 decay was therefore a property of the realisation, not of the resolution.
3. **T1 → T2 restart at κ_β 0.2 (C-P04B05-1P-T2):** there is no transient beyond the fluctuations, and the window means and profiles equal
   the donor's within 1.5σ. The tail at k_z > 56 holds 1.3e-4 of E on T2 against 1.6e-5 on T1. T2's outer third holds 5e-8.
4. **κ_β 0.1: the E1 kick has reached the line state.** Over 12000-14000, Q is 0.719 ± 0.005 against 0.715 ± 0.004 (L04-B03), and
   max dBx is 2.095 against 2.094. It is still "not settled" because its A8 window [7200, 14000] contains the climb. L04-B03 settled at 1.2e4.
5. **Low κ_β (0.05, 0.035): a shoulder at B = 0 is forming but is not yet a terrace.** At the zero crossing, the slope relative to the
   steepest slope falls from 0.23 to 0.18 (B01) and from 0.23 to 0.12 (B00); the terrace threshold is 0.10. The ±2 terraces narrow and
   2|c₃|/2|c₁| rises. max dBx stays at 2.0, so the level test sees none of this. In B00 the change has slowed over the last 4000;
   B01 is still changing (Q 0.65 → 0.59).
6. Stage A: 17 runs, 0 failures, 3 min 10 s. Both decayed runs appear as "decayed", with n empty, in summary.csv and as crosses in C1-C4.
   **Disk: 141.4 GiB = 151.8 GB** (section 3.8).

## 1. Stage A

From the worktree: `.venv/bin/python flucs-dev/zpinch_tools/analysis/zp_report.py runs/subcrit_pilot --jobs 4` (all runs and the campaign
outputs). Result: 17 runs, 0 failures, wall 3 min 10 s (187 s internal), max RSS 1.36 GB per worker. The cache was rebuilt for all 17 runs
(README.txt: "cache: computed"). The analysis git is aec274d. `runs/analysis/subcrit_pilot`: 304 → 378 MiB. Log: `logs/stageA.log`. Before the
rerun, the t = 1e4 outputs (without caches) were copied to `stageA_before_round2/`; they give the bracketed values in section 2.

- **Decayed runs:** summary.csv has K-P04B03-E03-T1 and K-P04B05-E1-T2 with verdict "decayed" and **n empty**. It also gives t_decay 6100 / 4400
  (rule "late"), transient level 1, transient Q 0.161 / 0.119 and transient ⟨max dBx⟩ 1.28 / 1.01. In C1_dbx_vs_kb.csv and C2_Q_vs_kb_by_n.csv,
  n is empty as well. In the four figures C1-C4 both are black crosses on the lower edge (thick for T1, thin for T2) under the legend
  entry "decayed". Their A8 column reads "n/a: decayed at t = …".
- Warning in Stage A: `stage_a.py:230: RuntimeWarning: invalid value encountered in divide`. It comes from dividing complex numbers by the NaN
  placeholder for records with c₁(B) = 0, and those records are masked on the next line. It is harmless, so no code was changed. No
  analysis bug was found: no fix was made and there are no commits besides the review scripts.
- The reopened runs were judged under their re-frozen rules **stationarity-3** (assess.log: "reopen … under stationarity-3"). Their
  previous-end values were judged under stationarity-2.

## 2. Table of the round-2 runs

All values unrounded: `table.csv`. Brackets give the same quantity at the run's previous end (t = 1e4, that window); the three new runs
have none. Level changes (pilot rule, `levels_round2.csv`):

- U04-B06: level 2 from the start, no change.
- C-P04B05-1P-T2: level 2, no change.
- K-P04B05-E1p-T2: 1 → 2 at t = 502 (T1: 376).

The pilot report gives the levels of the extended runs; there are no new changes.

**2a. Runs, outcomes, A8 window and tests; in brackets: at the previous end**

| run | κ_β | tier | ic | end (prev.) | outcome (prev.) | A8 window | length | τ_Q / τ_c1 | window/τ | Q drift z, rel | dBx drift z, change | switches, median range | failing (prev.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U04-B06-T1 | 0.2828 | T1 | continuation < L04-B05-T1 | 10000 | saturated | [4400, 10000] | 5600 | 20/45 | 124.0 | 0.8, +0.7% | -0.3, -0.005 | 0, 0.29 | - |
| C-P04B05-1P-T2 | 0.2 | T2 | continuation < K-P04B05-E1-T1 | 5000 | saturated | [500, 5000] | 4500 | 26/162 | 27.7 | -1.5, -1.1% | -1.2, -0.011 | 0, 0.20 | - |
| K-P04B05-E1p-T2 | 0.2 | T2 | kick E1 | 5000 | not settled (cap) | [2700, 5000] | 2300 | 39/44 | 52.0 | 0.5, +0.8% | 1.8, +0.015 | 0, 0.15 | length |
| L04-B03-T1 | 0.1 | T1 | continuation < L04-B04-T1 | 12000 (10000) | saturated (not settled (cap)) | [3950, 12000] | 8050 (8800) | 140/242 (400/472) | 33.3 (18.6) | 0.1, +0.1% (3.8, +3.1%) | -0.1, -0.000 (-0.8, -0.003) | 0, 0.18 (0, 0.14) | - (memory) |
| K-P04B03-E1-T1 | 0.1 | T1 | kick E1 | 14000 (10000) | not settled (cap) (not settled (cap)) | [7200, 14000] | 6800 (4800) | 959/1010 (791/843) | 6.7 (5.7) | 3.5, +19.5% (4.3, +29.2%) | 3.8, +0.021 (5.3, +0.044) | 0, 0.26 (0, 0.31) | memory+drift_Q (memory+drift_Q) |
| L04-B01-T1 | 0.05 | T1 | continuation < L04-B02-T1 | 14000 (10000) | not settled (cap) (not settled (cap)) | [3350, 14000] | 10650 (6450) | 1387/1510 (295/754) | 7.1 (8.6) | -3.6, -12.4% (-3.4, -3.8%) | -4.4, -0.023 (-0.7, -0.006) | 0, 0.19 (0, 0.18) | memory+drift_Q (memory) |
| L04-B00-T1 | 0.03536 | T1 | continuation < L04-B01-T1 | 14000 (10000) | not settled (cap) (not settled (cap)) | [7000, 14000] | 7000 (5600) | 304/653 (809/870) | 10.7 (6.4) | -3.0, -3.0% (-5.1, -11.6%) | -1.4, -0.009 (-0.8, -0.010) | 0, 0.16 (0, 0.14) | memory (memory+drift_Q) |

**2b. MSER points (c = at MSER's cap of half the series) and quarter means over the A8 window (run's end)**

| run | MSER Q / dBx / ln c1² | Q/Q_MHD quarters | max_y dBx quarters |
|---|---|---|---|
| U04-B06-T1 | 300 / 500 / 4400 | 0.508 0.502 0.508 0.508 | 2.23 2.24 2.22 2.24 |
| C-P04B05-1P-T2 | 300 / 500 / 350 | 0.59 0.58 0.582 0.576 | 2.16 2.17 2.15 2.16 |
| K-P04B05-E1p-T2 | 2700c / 2350 / 2700c | 0.587 0.571 0.582 0.585 | 2.15 2.17 2.17 2.18 |
| L04-B03-T1 | 1200 / 300 / 3950 | 0.701 0.727 0.715 0.716 | 2.09 2.09 2.09 2.09 |
| K-P04B03-E1-T1 | 7200c / 7150 / 7200c | 0.522 0.649 0.709 0.715 | 2.06 2.09 2.09 2.10 |
| L04-B01-T1 | 3350 / 300 / 3200 | 0.727 0.714 0.679 0.594 | 2.05 2.05 2.03 2.02 |
| L04-B00-T1 | 7000 / 300 / 7000 | 0.698 0.691 0.668 0.681 | 2.02 2.01 2.00 2.01 |

**2c. Window averages (outcome window); in brackets: at the previous end**

| run | window | Q/Q_MHD | ⟨max_y dBx⟩ | ⟨−min_y dBx⟩ | n | near n | trend ln c1² stat, last (1e-5 per R/vA) |
|---|---|---|---|---|---|---|---|
| U04-B06-T1 | [4400, 10000] | 0.507 ± 0.0021 | 2.233 ± 0.007 | 2.256 ± 0.0074 | 2 | 59% | 0.02±0.14, 2.3±4.7 |
| C-P04B05-1P-T2 | [500, 5000] | 0.582 ± 0.0022 | 2.160 ± 0.0046 | 2.158 ± 0.006 | 2 | 89% | -0.68±0.14, -10.5±1.6 |
| K-P04B05-E1p-T2 | [2700, 5000] | 0.581 ± 0.0047 | 2.166 ± 0.0042 | 2.159 ± 0.0065 | 2 | 88% | -0.36±0.40, -7.3±2.6 |
| L04-B03-T1 | [3950, 12000] | 0.715 ± 0.0038 (0.709 ± 0.0073) | 2.094 ± 0.0019 (2.094 ± 0.002) | 2.090 ± 0.0022 (2.092 ± 0.002) | 2 (2) | 100% (100%) | 0.05±0.06, -2.1±1.0 (0.25±0.07, -4.2±2.5) |
| K-P04B03-E1-T1 | [7200, 14000] | 0.649 ± 0.04 (0.511 ± 0.044) | 2.083 ± 0.0035 (2.046 ± 0.0061) | 2.077 ± 0.0059 (2.031 ± 0.015) | 2 (2) | 100% (99%) | 6.61±0.29, 4.3±1.3 (14.45±0.21, 8.3±1.6) |
| L04-B01-T1 | [3350, 14000] | 0.678 ± 0.026 (0.713 ± 0.0082) | 2.038 ± 0.0035 (2.045 ± 0.004) | 2.039 ± 0.0022 (2.043 ± 0.0024) | 2 (2) | 100% (100%) | -2.67±0.08, -3.4±4.1 (-1.38±0.09, 3.9±1.7) |
| L04-B00-T1 | [7000, 14000] | 0.684 ± 0.007 (0.743 ± 0.024) | 2.011 ± 0.0034 (2.020 ± 0.0047) | 2.006 ± 0.0028 (2.020 ± 0.007) | 2 (2) | 100% (100%) | -1.23±0.12, 1.8±3.7 (-3.28±0.14, -6.5±4.2) |

**2d. A5 phase, A6 profile, A7 memory; in brackets: at the previous end**

| run | drift (1e-3 rad per R/vA) | rms Δφ₁(25) | frac >0.3 rad | half-period residual | even share | terraces: value(width) | blocks | τ_int c1² / c2² |
|---|---|---|---|---|---|---|---|---|
| U04-B06-T1 | -0.01±0.08 | 0.014 | 0% | 1.4% | 0.00% | +2.10(0.75) -2.12(0.72) | 62 | 45/9 |
| C-P04B05-1P-T2 | -0.00±0.06 | 0.009 | 0% | 1.9% | 0.01% | +2.06(0.91) -2.06(0.93) | 13 | 162/47 |
| K-P04B05-E1p-T2 | 0.04±0.08 | 0.009 | 0% | 0.8% | 0.00% | +2.07(0.91) -2.05(0.93) | 26 | 44/11 |
| L04-B03-T1 | -0.00±0.02 (-0.00±0.01) | 0.004 (0.005) | 0% (0%) | 1.2% (1.8%) | 0.00% (0.01%) | +2.04(0.80) -2.03(0.80) | 16 | 242/88 (472/84) |
| K-P04B03-E1-T1 | 0.00±0.02 (0.00±0.02) | 0.005 (0.005) | 0% (0%) | 4.6% (11.3%) | 0.05% (0.32%) | +2.03(0.55) -2.03(0.55) | 3 | 1010/362 (843/92) |
| L04-B01-T1 | -0.00±0.01 (0.00±0.01) | 0.003 (0.003) | 0% (0%) | 1.8% (3.7%) | 0.01% (0.03%) | +2.02(0.28) -2.02(0.28) | 3 | 1510/350 (754/377) |
| L04-B00-T1 | -0.00±0.01 (-0.00±0.01) | 0.003 (0.002) | 0% (0%) | 1.2% (2.1%) | 0.00% (0.01%) | +2.00(0.19) -2.00(0.20) | 5 | 653/102 (870/412) |

**2e. FINAL lines (verbatim)**

```
U04-B06-T1: window [4400, 10000] (5600; MSER Q 300 dBx 500 ln|c1|^2 4400), tau_int 45 (x124.0), drift z Q 0.8 dBx -0.3, switches 0: settled; FINAL (outcome saturated)
C-P04B05-1P-T2: window [500, 5000] (4500; MSER Q 300 dBx 500 ln|c1|^2 350), tau_int 162 (x27.7), drift z Q -1.5 dBx -1.2, switches 0: settled; FINAL (outcome saturated)
K-P04B05-E1p-T2: window [2700, 5000] (2300; MSER Q 2700 dBx 2350 ln|c1|^2 2700), tau_int 44 (x52.0), drift z Q 0.5 dBx 1.8, switches 0: not settled (length 2300 < 3000); FINAL (cap 5000 reached; outcome not settled (cap))
L04-B03-T1: window [3950, 12000] (8050; MSER Q 1200 dBx 300 ln|c1|^2 3950), tau_int 242 (x33.3), drift z Q 0.1 dBx -0.1, switches 0: settled; FINAL (outcome saturated)
K-P04B03-E1-T1: window [7200, 14000] (6800; MSER Q 7200 dBx 7150 ln|c1|^2 7200), tau_int 1010 (x6.7), drift z Q 3.5 dBx 3.8, switches 0: not settled (memory: window 6800 = 6.7 tau_int (tau 1010) < 20 tau; Q drift z 3.5, +20%); FINAL (cap 14000 reached; outcome not settled (cap))
L04-B01-T1: window [3350, 14000] (10650; MSER Q 3350 dBx 300 ln|c1|^2 3200), tau_int 1510 (x7.1), drift z Q -3.6 dBx -4.4, switches 0: not settled (memory: window 10650 = 7.1 tau_int (tau 1510) < 20 tau; Q drift z -3.6, -12%); FINAL (cap 14000 reached; outcome not settled (cap))
L04-B00-T1: window [7000, 14000] (7000; MSER Q 7000 dBx 300 ln|c1|^2 7000), tau_int 653 (x10.7), drift z Q -3.0 dBx -1.4, switches 0: not settled (memory: window 7000 = 10.7 tau_int (tau 653) < 20 tau); FINAL (cap 14000 reached; outcome not settled (cap))
```

A8 rules at the ends: [('stationarity-3 (2026-12-18)', 'frozen in the run')]; at the previous ends (Stage A outputs of 17 Dec 04:04): [('stationarity-2 (2026-12-15)', 'frozen in the run')].

## 3. Checks and comparisons

Logs of every number below: `logs/pair_tier.txt`, `logs/two_states.txt`, `logs/lowkb.txt`, `logs/converge.txt`, `logs/odds.txt`.

### 3.1 Padded kick on the GPU

Both `t0100/run.log` files contain the same line up to the last field:

```
[ZPinchFourier] Kick: band 0 < kperp <= 3.0, |kz| <= 2.0, 162 stored modes/field, seed 257; E parts = 5.9607325000000003e+01, 5.9607324999999996e+01, 5.9607325000000010e+01, 5.9607325000000010e+01 (E_kick = 2.3842930000000001e+02); streamer A = 0.0, R = 0.0; E_box = 2.3842930000000001e+02
```

K-P04B05-E1p-T2 adds **"; drawn on nz = 256, padded"**. The t = 0 records are identical too: E = 2.3842930000000007e+02 and
Q/Q_MHD = 2.4348440901856472e-01 in both. The unpadded K-P04B05-E1-T2 had E_kick = 2.3842930000000004e+02, other parts and
Q(0) = -0.18. **The kick_nz path works on the GPU.**

### 3.2 Same field, two grids (κ_β 0.2, E1): K-P04B05-E1-T1 (nz 256) vs K-P04B05-E1p-T2 (nz 512)

Figure `fig_pair_overlay.png` (Q, E_turb, ±dBx extrema, 2|c₁|, 2|c₂|; 0-5000).

- **When they differ.** Relative difference of E (interpolated):

  | t | 0.05 | 0.2 | 0.5 | 1 | 5 | 50 | 100 |
  |---|---|---|---|---|---|---|---|
  | rel. diff. of E | 6e-6 | 3.3e-3 | 5.4e-2 | 6.9e-2 | 1.1e-2 | 0.23 | 0.39 |

  The kick's energy falls from 238 to 85 by t = 1 and to 11 by t = 5: a fast cascade that reaches the k_z cut-off. T1's cut-off (85) and
  ν_z (7.5e-14, against 5.9e-16 on T2) act on it, so the runs part at t ≈ 0.2 and chaos does the rest. In the 50-R/v_A medians the
  difference is visible from t ≈ 30-100: E_turb, 2|c₁| (+52 % at t = 30) and 2|c₂| (T1 0.6-0.8 until ~2600; T2p 0.2-0.3, with a burst to ~0.6 around 1500).
- **Same level at the end.** T2p's 2|c₁| reaches 2.2 (50-median) at 2269, T1's at 3188; from ~3700 on, both curves lie on top of each other.

  | [3700, 5000] | T1 | T2p | diff. |
  |---|---|---|---|
  | Q/Q_MHD | 0.584 ± 0.005 | 0.582 ± 0.007 | -0.3σ |
  | E_turb | 14.32 ± 0.18 | 14.27 ± 0.17 | -0.2σ |
  | ⟨max dBx⟩ | 2.162 ± 0.008 | 2.173 ± 0.005 | +1.1σ |
  | ⟨−min dBx⟩ | 2.156 ± 0.007 | 2.157 ± 0.008 | +0.1σ |
  | 2\|c₁\| | 2.323 ± 0.003 | 2.323 ± 0.009 | 0.0σ |
  | 2\|c₂\| | 0.082 ± 0.007 | 0.081 ± 0.006 | -0.1σ |

  Over T2p's A8 window [2700, 5000], T1 is still lower (Q 0.551 ± 0.023 against 0.581 ± 0.005; 2|c₁| 2.26 against 2.32; 1.3-2.2σ),
  because it is still climbing. T2p's A8 values also equal T1's own outcome window [3650, 10000]: Q 0.581 / 0.585, max dBx 2.166 / 2.163,
  2|c₁| 2.322 / 2.319. Profiles: max |Δ⟨B⟩| = 0.030; terraces +2.065(0.91) −2.053(0.93) against +2.062(0.89) −2.063(0.90).
- **Reading:** with the same field, T2 does not decay but follows T1 into the same n = 2 state, only faster. The pilot's T2 decay therefore
  came from a different realisation near a basin boundary, as the pilot report suggested. One pair; no seed scan.

### 3.3 Tier change (κ_β 0.2): C-P04B05-1P-T2 vs its donor K-P04B05-E1-T1

C restarts on nz 512 from the donor's state at t = 10000.18. Figures: `fig_tier_restart.png` (donor 9000-10000, C at donor time + 1e4),
`fig_tier_profiles.png`, `fig_kz.png`.

**First 500 after the restart.** Means of the donor's last 500 and over successive spans of C:

| | donor 9500-10000 | C 0-10 | 10-50 | 50-100 | 100-200 | 200-300 | 300-500 |
|---|---|---|---|---|---|---|---|
| Q/Q_MHD | 0.586 | 0.579 | 0.586 | 0.587 | 0.581 | 0.576 | 0.570 |
| ⟨max dBx⟩ | 2.151 | 2.118 | 2.153 | 2.184 | 2.137 | 2.149 | 2.182 |
| 2\|c₁\| | 2.307 | 2.304 | 2.320 | 2.321 | 2.321 | 2.285 | 2.304 |
| 2\|c₂\| | 0.069 | 0.049 | 0.048 | 0.052 | 0.063 | 0.067 | 0.112 |
| E_xline | 0.403 | 0.615 | 0.278 | 0.356 | 0.401 | 0.374 | 0.384 |

Everything stays within the donor's fluctuations. Only 2|c₂| dips for ~100 and E_xline jumps briefly in the first 10. The state carries
over without a transient, and the k_z spectrum takes its T2 shape within the first window (below).

**Window means**, C over [500, 5000] against the donor over [3650, 10000]:

| | C [500, 5000] | donor | diff. |
|---|---|---|---|
| Q/Q_MHD | 0.582 ± 0.002 | 0.585 ± 0.002 | -1.0σ |
| E_turb | 14.20 ± 0.08 | 14.30 ± 0.08 | -0.9σ |
| ⟨max dBx⟩ | 2.160 ± 0.005 | 2.163 ± 0.004 | -0.4σ |
| ⟨−min dBx⟩ | 2.158 ± 0.006 | 2.163 ± 0.005 | -0.5σ |
| 2\|c₁\| | 2.317 ± 0.006 | 2.319 ± 0.004 | -0.3σ |
| 2\|c₂\| | 0.087 ± 0.006 | 0.077 ± 0.003 | +1.5σ |
| E_xline | 0.395 ± 0.010 | 0.395 ± 0.009 | 0.0σ |

**Time-averaged profiles:**

| | C | donor |
|---|---|---|
| terraces | +2.059(0.91) −2.057(0.93) | +2.062(0.89) −2.063(0.90) |
| 2\|c_k\| of ⟨B⟩, k = 1..4 | 2.317, 0.020, 0.253, 0.010 | 2.320, 0.005, 0.249, 0.0005 |

max |Δ⟨B⟩| = 0.033 (1.6 % of the peak) and max |Δ⟨u∥⟩| = 0.16. The even harmonics are slightly larger in C (2|c₂| 0.020 against 0.005), still 1 % of 2|c₁|.

**k_z spectra** (`zp_spectra`, 100-R/v_A segments):

| run, window | outer third of k_z | E(k_z > 56)/E | k_z,rms | parallel share of dissipation |
|---|---|---|---|---|
| donor T1 [9000, 10000] | 1.6e-5 (k_z > 56) | 1.6e-5 | 2.95 | 5.4 % |
| C T2 [0, 500] | 4.7e-8 (k_z > 113) | 1.28e-4 | 3.16 | 0.2 % |
| C T2 [500, 1500] | 4.5e-8 | 1.26e-4 | 3.16 | 0.2 % |
| C T2 [4000, 5000] | 4.7e-8 | 1.26e-4 | 3.16 | 0.2 % |
| E1p-T2 [4000, 5000] | 4.6e-8 | 1.28e-4 | 3.16 | 0.2 % |

T1's tail beyond k_z = 56 holds 8 times less energy than T2's, because ν_z and the cut-off take it. That is 1e-4 of E, and the means
and profiles above do not change. T2 is resolved by a wide margin. The C run's spectrum is the same from its first 500 on.

### 3.4 Two states at κ_β 0.2828: U04-B06-T1 vs L04-B06-T1

Figures `fig_levels_U04-B06-T1.png`, `fig_levels_L04-B06-T1.png` and `fig_two_states_profiles.png`. Outcome windows: U04 [4400, 10000] and
L04 [3650, 10000]. Over the same window [4400, 10000] the values agree with the outcome-window values to 0.01.

| | U04-B06-T1 (from below, 1P) | L04-B06-T1 (from above, 2P) |
|---|---|---|
| verdict | saturated, settled (τ_int 45, ×124) | not settled (cap): memory 15.8 τ (τ 402) |
| Q/Q_MHD | **0.507 ± 0.002** | **1.253 ± 0.017** |
| ⟨max dBx⟩ / ⟨−min dBx⟩ | 2.233 ± 0.007 / 2.256 ± 0.007 | 3.897 ± 0.016 / 3.915 ± 0.012 |
| n, near n | 2, 59 % | 4, 71 % |
| E_turb, E_line | 18.0, 58.7 | 34.6, 139.4 |
| E_xline | 0.580 ± 0.013 | 0.529 ± 0.009 |
| time mean 2\|c_k(B)\|, k = 1..4 | 2.340, 0.115, 0.245, 0.117 | 3.920, 0.187, 0.213, 0.154 |
| time mean 2\|c_k(ū∥)\|, k = 1..4 | 15.01, 0.726, 1.071, 0.423 | 23.13, 1.042, 1.221, 0.568 |
| 2\|c_k\| of time-averaged ⟨B⟩ | 2.340, 0.015, 0.221, 0.007 | 3.920, 0.027, 0.125, 0.004 |
| 2\|c_k\| of time-averaged ⟨ū∥⟩ | 15.01, 0.067, 0.960, 0.028 | 23.12, 0.143, 1.038, 0.031 |
| \|c₁(ū∥)/c₁(B)\| | 6.42 ± 0.03 | 5.90 ± 0.03 |
| A6 terraces value(width) | +2.105(0.75) −2.124(0.72) | +3.786(0.30) −3.802(0.30) |
| half-period residual, even share | 1.4 %, 0.00 % | 1.4 %, 0.00 % |

**Levels visited.** The table gives the share of the outcome window in each band of the raw extrema. The share within ±0.25 of the
integer is shown both raw and for the 50-R/v_A median.

| | [1.75, 2.25) | [2.25, 2.5) | [2.5, 2.75) | [2.75, 3.25) | [3.25, 3.75) | [3.75, 4.25) | [4.25, 4.5) | ≥ 4.5 |
|---|---|---|---|---|---|---|---|---|
| U04 max (near 2: 59 % / median 64 %) | 58.5 % | 39.6 % | 1.9 % | 0 | 0 | 0 | 0 | 0 |
| U04 −min (near 2: 52 % / 57 %) | 52.0 % | 44.2 % | 3.6 % | 0.2 % | 0 | 0 | 0 | 0 |
| L04 max (near 4: 69 % / 88 %) | 0 | 0 | 0 | 0.5 % | 24.5 % | 69.4 % | 5.2 % | 0.3 % |
| L04 −min (near 4: 73 % / 95 %) | 0 | 0 | 0 | 0.3 % | 21.1 % | 72.6 % | 5.7 % | 0.3 % |

- **Transitions:** none in either run (pilot rule: the 50-median leaves level ± 0.5 for ≥ 300).
- U04-B06: the 50-median is at level 2 in 36 visits of ≥ 50 R/v_A (5457 of 9700 R/v_A, longest 459). In between it is above 2.25, never
  at another level. Its 500-medians are 2.19-2.33 over the whole run; the 1-99 % range in the window is 2.00-2.53.
- So the low "near n" share is an offset (mean 2.23, a wide top) and not intermittency. L04-B06 sits on the other side of its level
  (mean 3.90, 24.5 % of the time in [3.25, 3.75)).

**Reading:** for 1e4 each, the line from above keeps n = 4 and the upward line keeps n = 2: hysteresis at κ_β 0.2828. Q differs by a
factor of 2.5. On the n = 2 branch, Q falls with κ_β: 0.584 (κ_β 0.2) → 0.507 (0.2828) → 0.384 (L04-B08, 0.5657, which wanders 1-4).
The upward n = 2 profile is flatter-topped (wider terraces 0.74, 2|c₃|/2|c₁| 0.094) than the n = 4 one (0.30, 0.032).

### 3.5 Low κ_β: L04-B01 (0.05) and L04-B00 (0.0354), 2000-R/v_A windows

Stage A was rerun with `--window w0,w1 --what runs` into a scratch folder (unchanged code), one run per window; the numbers.json of each
window are in `windows/`. Table `lowkb_windows.csv`; figure `fig_lowkb_profiles.png`.

The columns are:
- 2|c₁|, 2|c₃|: of the time-averaged profile (the time means of 2|c_k| agree to 0.001).
- s₀: |d_y⟨B⟩| at the zero crossings divided by max |d_y⟨B⟩|. A terrace at B = 0 needs s₀ < 0.10, the A6 threshold.
- w₀: width of |⟨B⟩| < 0.5 around each crossing.

| run | window | Q/Q_MHD | ⟨max dBx⟩ | 2\|c₁\| | 2\|c₃\| | c₃/c₁ | A6 terraces value(width) | s₀ | w₀ |
|---|---|---|---|---|---|---|---|---|---|
| L04-B01 | 4000-6000 | 0.725 | 2.043 | 1.903 | 0.252 | 0.132 | +2.016(0.40) −2.019(0.40) | 0.232 | 0.93 |
| | 6000-8000 | 0.714 | 2.053 | 1.873 | 0.290 | 0.155 | +2.030(0.36) −2.023(0.36) | 0.213 | 0.98 |
| | 8000-10000 | 0.694 | 2.036 | 1.844 | 0.304 | 0.165 | +2.015(0.31) −2.023(0.31) | 0.229 | 1.00 |
| | 10000-12000 | 0.653 | 2.031 | 1.786 | 0.345 | 0.193 | +2.015(0.25) −2.024(0.25) | 0.204 | 1.06 |
| | 12000-14000 | 0.589 | 2.021 | 1.690 | 0.402 | 0.238 | +2.008(0.19) −2.009(0.18) | 0.179 | 1.17 |
| L04-B00 | 4000-6000 | 0.808 | 2.033 | 1.839 | 0.305 | 0.166 | +2.019(0.29) −2.023(0.30) | 0.232 | 1.00 |
| | 6000-8000 | 0.735 | 2.011 | 1.768 | 0.335 | 0.189 | +2.000(0.21) −2.017(0.24) | 0.256 | 1.05 |
| | 8000-10000 | 0.700 | 2.015 | 1.719 | 0.370 | 0.216 | +2.003(0.21) −1.988(0.20) | 0.180 | 1.11 |
| | 10000-12000 | 0.668 | 2.007 | 1.665 | 0.409 | 0.246 | +1.997(0.17) −1.994(0.18) | 0.166 | 1.19 |
| | 12000-14000 | 0.678 | 2.009 | 1.684 | 0.412 | 0.244 | +1.998(0.20) −1.997(0.19) | 0.120 | 1.19 |

**Is a flat region at B = 0 forming?** A shoulder is, but it is not yet flat:
- In every window the A6 table still finds only the two terraces at ±2.0, and they narrow (B01 0.40 → 0.19, B00 0.29 → 0.19).
- The slope at the zero crossing falls relative to the steepest slope: B01 0.23 → 0.18, B00 0.23 → 0.12, close to the threshold 0.10.
- The region |⟨B⟩| < 0.5 widens: 0.93 → 1.17 and 1.00 → 1.19.
- 2|c₃|/2|c₁| rises steadily: 0.13 → 0.24 and 0.17 → 0.24.

The figure shows the profile turning from a ±2 square-ish wave into a three-step shape: −2, a shoulder at 0, +2. B00 has nearly stopped
over the last 4000 (2|c₁| 1.665 / 1.684, 2|c₃| 0.409 / 0.412, Q 0.668 / 0.678); only s₀ is still falling. B01 is still moving fast
(2|c₁| −0.10, Q −0.06 per 2000). In both, max dBx stays at 2.01-2.05, so the level and n columns do not show this.

### 3.6 κ_β 0.1: K-P04B03-E1-T1 (kick) vs L04-B03-T1 (line)

Figure `fig_converge_kb01.png`; table `converge_kb01.csv`. The kick's 2000-R/v_A window means against the line run's outcome window
[3950, 12000] (Q 0.715 ± 0.004, max dBx 2.094 ± 0.002, 2|c₁| 2.204 ± 0.006, 2|c₃| 0.104 ± 0.006):

| window | kick Q | kick max dBx | kick 2\|c₁\| | kick 2\|c₃\| | kick − line (Q, dBx, c₁, c₃) | line Q, max dBx in the same window |
|---|---|---|---|---|---|---|
| 0-2000 | 0.249 ± 0.04 | 1.50 ± 0.2 | 1.21 | 0.354 | −12σ, −3σ, −9σ, +6σ | 0.733, 2.097 |
| 2000-4000 | 0.344 ± 0.009 | 1.862 ± 0.05 | 1.45 | 0.423 | −37σ, −5σ, −31σ, +12σ | 0.688, 2.092 |
| 4000-6000 | 0.391 ± 0.009 | 1.980 ± 0.01 | 1.56 | 0.442 | −33σ, −11σ, −37σ, +36σ | 0.703, 2.095 |
| 6000-8000 | 0.459 ± 0.01 | 2.036 ± 0.006 | 1.72 | 0.368 | −19σ, −9σ, −15σ, +12σ | 0.727, 2.093 |
| 8000-10000 | 0.605 ± 0.03 | 2.072 ± 0.005 | 2.03 | 0.126 | −4σ, −4σ, −4σ, +0.6σ | 0.715, 2.094 |
| 10000-12000 | 0.687 ± 0.02 | 2.095 ± 0.004 | 2.17 | 0.088 | −1.7σ, +0.3σ, −1.4σ, −0.8σ | 0.716, 2.094 |
| 12000-14000 | **0.719 ± 0.005** | **2.095 ± 0.004** | 2.22 | 0.122 | +0.6σ, +0.3σ, +2.1σ, +2.3σ | (line ended at 12000) |

The 1000-R/v_A means of the kick from 11000 on are Q 0.712, 0.719, 0.720 and max dBx 2.095, 2.094, 2.096: flat. **It has stopped
converging: it is there.** It reached the line's max dBx at ~10000 and its Q at ~11000. 2|c₁| and 2|c₃| are 2σ above the line's long mean,
within the line run's own 2000-window scatter (2|c₁| 2.17-2.23, 2|c₃| 0.068-0.129). The κ_β 0.1 point has one state, reached from both sides.

### 3.7 Not settled: L04-B01, L04-B00, K-P04B03-E1-T1, K-P04B05-E1p-T2

The odds come from the pilot's model, unchanged (`extend_odds.csv`). The run's series is extended by 60 resampled continuations: 1000-R/v_A
blocks from the second half of its A8 window. "S": that half repeats. "T": its linear trend also goes on. Each continuation is judged by
the run's frozen rules. Cost: FLUCS ms/step from the last 5 segments on H200 (T1 12.7, T2 22.0) plus the measured per-segment overhead.
Disk: the outputs of the last 5 segments, scaled. Recommendation only: nothing was submitted.

| run | failing (values) | odds +2000 S / T | +4000 S / T | GPU-h H200 +2000 / +4000 | disk GB +2000 / +4000 | recommendation |
|---|---|---|---|---|---|---|
| L04-B01-T1 | memory 7.1 τ (τ_c1 1510, τ_Q 1387); Q drift z −3.6, −12 % | 0 / 0 % | 0 / 0 % | 1.1 / 2.1 | 0.30 / 0.60 | leave, or +4000 only to see where the profile goes; τ measures the trend (Q 0.65 → 0.59 in the last 4000), so it will not settle |
| L04-B00-T1 | memory 10.7 τ (τ_c1 653, τ_Q 304) | 100 / 13 % | 100 / 28 % | 1.0 / 1.9 | 0.30 / 0.60 | **+2000** if a settled label is wanted: harmonics and Q are flat over the last 4000; s₀ still drifts |
| K-P04B03-E1-T1 | memory 6.7 τ (τ_c1 1010, τ_Q 959); Q drift z 3.5, +20 % | 0 / 0 % | 0 / 0 % | 1.6 / 3.2 | 0.30 / 0.60 | none: it equals L04-B03 (3.6); the climb stays in the MSER window, so +4000 would not change the label |
| K-P04B05-E1p-T2 | length 2300 < 3000 (τ 44, ×52; drifts pass) | 100 / 100 % | 100 / 100 % | 4.2 / 8.4 | 0.36 / 0.72 | none for physics (3.2 is answered; C-P04B05-1P-T2 gives a settled T2 value); +2000 if the label matters |

All four together at +2000: 7.9 GPU-h, 1.3 GB. The recommended L04-B00 +2000 alone: 1.0 GPU-h, 0.3 GB.

### 3.8 Disk

- `du -s -k ~` = 148 270 405 KiB = **141.4 GiB = 151.8 GB**. Against 150 GiB: 8.6 GiB free (3.6 after the 5 GiB reserve). **Against 150 decimal
  GB: over by 1.8 GB.** The quota question from the pilot report is still open.
- `runs/subcrit_pilot` 27 329 302 KiB = 26.1 GiB (pilot report: 20.7 GiB; round 2 added ~5.4 GiB, forecast 6.3).
- `runs/analysis` 722 657 KiB = 706 MiB, of which `runs/analysis/subcrit_pilot` is 378 MiB.
- This task wrote `runs/review/round2` (121 MiB, of which 120 MiB is the copy of the previous Stage A in `stageA_before_round2/`) and +74 MiB
  in `runs/analysis/subcrit_pilot`. The windowed Stage A of 3.5 went to a scratch folder outside `~` (340 MB, session scratch).
- Nothing was deleted.
