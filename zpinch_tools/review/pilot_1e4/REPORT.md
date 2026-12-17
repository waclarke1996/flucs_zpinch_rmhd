# Subcritical pilot at t = 1e4: analysis (17 Dec 2026)

Runs: `runs/subcrit_pilot` (14 runs, all FINAL at 1e4, cap 1e4, rules "stationarity-2"). Read-only: no run, point.json, FINAL,
queue entry or campaign code was changed. Scripts: `zpinch_tools/review/pilot_1e4/` (flucs branch `pilot-1e4`, off zpinch 1655cda).
Units: t in R/v_A, rates per R/v_A, Q = Q/Q_MHD; dBx = δB̄_x of the mean line; c_k = its k_y = k coefficient (amplitude 2|c_k|).

## Main results

1. **κ_β = 0.2 has one long-time state in T1.** The line run L04-B05 and both kicks end at the same values: Q 0.584 / 0.585 /
   0.580, ⟨max dBx⟩ 2.18 / 2.16 / 2.17. The value 3.63 of L04-B05 at t = 1500 was a transient (4→3 at 1373, 3→2 at 3029).
2. **κ_β = 0.1:** the E1 kick is still climbing towards the line run's state (Q 0.67 in the last 500, L04-B03: 0.71; 2|c₁| 2.12
   against 2.18). The E0.3 kick decayed.
3. **Two runs decayed and neither is labelled so:** K-P04B03-E03-T1 reads "saturated", K-P04B05-E1-T2 "not settled (cap)". Both
   sat near level 1 for 1300-2200, declined slowly, then collapsed. What is left is one undamped k_y = k_z = 0 mode, which the
   decay rule counts as turbulence (section 4).
4. Of the 12 live runs, 6 are settled and 6 are not. Of those 6, only L04-B03 is likely to settle with
   +2000 whether or not its present trend goes on (section 5).
5. **T1 is resolved in k_z at κ_β = 0.2.** The T1/T2 pair does not isolate resolution: the two kicks differ from t = 0 (section 6).
6. **Disk: 140.4 GiB = 150.7 GB used.** If the quota is 150 decimal GB, the home folder is already over it (section 7).

## 1. Stage A at t = 1e4

`zp_report.py runs/subcrit_pilot --jobs 4`: 14 runs + campaign outputs, 0 failures, wall 3 min 01 s, max RSS 1.05 GB per worker.
The cache rebuilt on its own (README.txt of all 14 runs: "cache: computed"), analysis git 1655cda, clean. `runs/analysis/subcrit_pilot`
is now 304 MiB (before: 95 MiB). The A8 windows and verdicts equal the FINAL lines. No bug found in `zpinch_tools/analysis/`; no
analysis code changed. The previous outputs (without caches) are kept in `stageA_before_1e4/`; they give the bracketed values below.

## 2. Table

All values, unrounded: `table.csv`. Brackets: the same quantity at the run's previous end (window of that time). The previous A8
tests used "stationarity-1", whose switch test counts more, so compare the switch counts only within one time.
For the two decayed runs the n, phase, profile and terrace entries describe noise at dBx < 0.1, not a streamer.

**2a. Runs, outcomes, A8 window and tests; in brackets: at the previous end**

| run | κ_β | tier | ic | prev. end | outcome (prev.) | A8 window | length | τ_Q / τ_c1 | window/τ | Q drift z, rel | dBx drift z, change | switches, median range | failing (prev.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L04-B08-T1 | 0.5657 | T1 | continuation < P04B09-T2-k8 | 1500 | saturated (saturated) | [300, 10000] | 9700 (650) | 48/209 (9/30) | 46.4 (21.9) | 1.1, +9.7% (0.7, +8.7%) | 1.6, +0.347 (-1.1, -0.285) | 23, 3.78 (6, 1.78) | - (length+switches) |
| L04-B07-T1 | 0.4 | T1 | continuation < L04-B08-T1 | 4300 | not settled (cap) (not saturated (cap)) | [1650, 10000] | 8350 (2650) | 114/225 (23/89) | 37.1 (29.7) | -2.0, -4.3% (-0.1, -0.3%) | -3.6, -0.126 (1.2, +0.054) | 0, 1.08 (5, 0.75) | drift_dbx (length+switches) |
| L04-B06-T1 | 0.2828 | T1 | continuation < L04-B07-T1 | 1500 | not settled (cap) (saturated) | [3650, 10000] | 6350 (1200) | 138/402 (65/121) | 15.8 (9.9) | 2.9, +5.1% (-1.9, -7.2%) | 1.3, +0.044 (-1.0, -0.108) | 0, 0.73 (2, 0.93) | memory (length+memory+switches) |
| L04-B05-T1 | 0.2 | T1 | continuation < L04-B06-T1 | 1500 | saturated (saturated) | [3500, 10000] | 6500 (650) | 61/123 (64/98) | 53.0 (6.7) | -0.1, -0.1% (-2.2, -6.5%) | -1.1, -0.009 (-4.0, -0.167) | 0, 0.32 (0, 0.41) | - (length+memory+drift_dbx) |
| L04-B04-T1 | 0.1414 | T1 | continuation < L04-B05-T1 | 4300 | saturated (not saturated (cap)) | [1800, 10000] | 8200 (2100) | 69/150 (34/139) | 54.7 (15.1) | -0.8, -0.8% (-1.1, -1.4%) | 1.3, +0.007 (-0.2, -0.002) | 0, 0.19 (0, 0.14) | - (length+memory) |
| L04-B03-T1 | 0.1 | T1 | continuation < L04-B04-T1 | 1500 | not settled (cap) (saturated) | [1200, 10000] | 8800 (800) | 400/472 (38/8) | 18.6 (21.2) | 3.8, +3.1% (-1.3, -2.0%) | -0.8, -0.003 (0.7, +0.007) | 0, 0.14 (0, 0.08) | memory (length) |
| L04-B02-T1 | 0.07071 | T1 | continuation < L04-B03-T1 | 1500 | saturated (saturated) | [3000, 10000] | 7000 (650) | 56/123 (66/38) | 56.7 (9.9) | -1.3, -1.0% (-3.4, -3.2%) | 0.1, +0.001 (1.6, +0.010) | 0, 0.20 (0, 0.05) | - (length+memory) |
| L04-B01-T1 | 0.05 | T1 | continuation < L04-B02-T1 | 1500 | not settled (cap) (saturated) | [3550, 10000] | 6450 (950) | 295/754 (70/100) | 8.6 (9.5) | -3.4, -3.8% (-0.5, -1.4%) | -0.7, -0.006 (0.1, +0.001) | 0, 0.18 (0, 0.06) | memory (length+memory) |
| L04-B00-T1 | 0.03536 | T1 | continuation < L04-B01-T1 | 1500 | not settled (cap) (saturated) | [4400, 10000] | 5600 (650) | 809/870 (36/26) | 6.4 (17.9) | -5.1, -11.6% (-1.1, -1.4%) | -0.8, -0.010 (-1.0, -0.006) | 0, 0.14 (0, 0.08) | memory+drift_Q (length+memory) |
| K-P04B03-E1-T1 | 0.1 | T1 | kick E1 | 1500 | not settled (cap) (saturated) | [5200, 10000] | 4800 (950) | 791/843 (94/49) | 5.7 (10.1) | 4.3, +29.2% (2.9, +4.3%) | 5.3, +0.044 (2.3, +0.079) | 0, 0.31 (0, 0.35) | memory+drift_Q (length+memory) |
| K-P04B03-E03-T1 | 0.1 | T1 | kick E0.3 | 1500 | saturated (saturated) | [5200, 10000] | 4800 (650) | 232/135 (23/26) | 20.7 (24.9) | -1.2, -200.0% (-3.5, -3.2%) | -1.5, -0.060 (-1.1, -0.073) | 0, 0.41 (0, 0.42) | - (length) |
| K-P04B05-E1-T1 | 0.2 | T1 | kick E1 | 5000 | saturated (not saturated (cap)) | [3650, 10000] | 6350 (2300) | 28/86 (243/276) | 74.2 (8.3) | 1.1, +0.9% (2.5, +12.1%) | -0.0, -0.000 (1.9, +0.032) | 0, 0.20 (0, 0.25) | - (length+memory) |
| K-P04B05-E03-T1 | 0.2 | T1 | kick E0.3 | 4500 | saturated (saturated) | [2700, 10000] | 7300 (2050) | 39/91 (81/102) | 79.8 (20.2) | -2.5, -1.8% (2.3, +5.4%) | -2.0, -0.015 (0.6, +0.016) | 0, 0.25 (0, 0.29) | - (length) |
| K-P04B05-E1-T2 | 0.2 | T2 | kick E1 | 2100 | not settled (cap) (saturated) | [5200, 10000] | 4800 (1150) | 64/386 (82/70) | 12.4 (14.1) | -0.6, -93.1% (-1.8, -18.0%) | -5.2, -0.011 (-1.1, -0.052) | 0, 0.02 (1, 0.56) | memory (length+memory+switches) |

**2b. MSER points (c = at MSER's cap of half the series) and quarter means over the A8 window (t = 1e4)**

| run | MSER Q / dBx / ln c1² | Q/Q_MHD quarters | max_y dBx quarters |
|---|---|---|---|
| L04-B08-T1 | 300 / 300 / 300 | 0.336 0.394 0.367 0.438 | 2.08 2.37 2.31 2.83 |
| L04-B07-T1 | 1550 / 1550 / 1650 | 1.11 1.11 1.06 1.06 | 4.03 4.03 3.89 3.92 |
| L04-B06-T1 | 450 / 300 / 3650 | 1.23 1.21 1.27 1.3 | 3.91 3.84 3.89 3.95 |
| L04-B05-T1 | 3500 / 3200 / 3450 | 0.584 0.583 0.588 0.578 | 2.19 2.17 2.17 2.17 |
| L04-B04-T1 | 1650 / 1700 / 1800 | 0.661 0.66 0.659 0.651 | 2.12 2.11 2.12 2.13 |
| L04-B03-T1 | 1200 / 300 / 700 | 0.7 0.695 0.724 0.716 | 2.10 2.10 2.09 2.09 |
| L04-B02-T1 | 1150 / 300 / 3000 | 0.745 0.761 0.748 0.743 | 2.07 2.07 2.07 2.07 |
| L04-B01-T1 | 3350 / 300 / 3550 | 0.727 0.725 0.71 0.689 | 2.04 2.05 2.05 2.03 |
| L04-B00-T1 | 3050 / 300 / 4400 | 0.813 0.759 0.698 0.701 | 2.04 2.01 2.02 2.01 |
| K-P04B03-E1-T1 | 500 / 5200c / 2550 | 0.416 0.457 0.529 0.643 | 2.01 2.04 2.05 2.08 |
| K-P04B03-E03-T1 | 5200c / 5200c / 5200c | 0.00449 -5.03e-06 -5.27e-07 8.19e-07 | 0.17 0.06 0.06 0.05 |
| K-P04B05-E1-T1 | 3650 / 3100 / 3600 | 0.583 0.582 0.58 0.595 | 2.16 2.16 2.17 2.16 |
| K-P04B05-E03-T1 | 2650 / 2700 / 2650 | 0.586 0.584 0.571 0.578 | 2.18 2.18 2.16 2.17 |
| K-P04B05-E1-T2 | 5200c / 5200c / 5200c | 2.35e-07 1.84e-07 7.34e-08 7.96e-08 | 0.04 0.03 0.03 0.02 |

**2c. Window averages (outcome window); in brackets: at the previous end**

| run | window | Q/Q_MHD | ⟨max_y dBx⟩ | ⟨−min_y dBx⟩ | n | near n | trend ln c1² stat, last (1e-5 per R/vA) |
|---|---|---|---|---|---|---|---|
| L04-B08-T1 | [300, 10000] | 0.384 ± 0.017 (0.353 ± 0.032) | 2.399 ± 0.12 (2.262 ± 0.17) | 2.396 ± 0.13 (2.237 ± 0.18) | 2 (2) | 17% (21%) | 10.84±2.48, -369.1±187.7 (-32.76±52.49, -381.6±116.9) |
| L04-B07-T1 | [1650, 10000] | 1.09 ± 0.013 (0.966 ± 0.11) | 3.966 ± 0.021 (3.685 ± 0.26) | 4.003 ± 0.017 (3.738 ± 0.23) | 4 (4) | 66% (49%) | -0.89±0.18, 11.7±4.9 (23.54±2.21, 1.5±3.8) |
| L04-B06-T1 | [3650, 10000] | 1.25 ± 0.017 (1.29 ± 0.034) | 3.897 ± 0.016 (3.895 ± 0.06) | 3.915 ± 0.012 (3.980 ± 0.034) | 4 (4) | 71% (72%) | 1.37±0.17, 8.6±3.9 (-16.39±1.95, -42.5±6.0) |
| L04-B05-T1 | [3500, 10000] | 0.584 ± 0.0031 (1.23 ± 0.033) | 2.176 ± 0.0039 (3.627 ± 0.096) | 2.171 ± 0.0056 (3.607 ± 0.066) | 2 (4) | 84% (33%) | -0.35±0.09, -2.9±1.7 (-20.93±1.50, -29.3±3.1) |
| L04-B04-T1 | [1800, 10000] | 0.658 ± 0.0033 (0.77 ± 0.08) | 2.121 ± 0.0028 (2.283 ± 0.13) | 2.123 ± 0.0027 (2.417 ± 0.21) | 2 (2) | 99% (74%) | -0.18±0.07, 0.6±1.6 (-17.74±1.32, 6.2±1.9) |
| L04-B03-T1 | [1200, 10000] | 0.709 ± 0.0073 (0.743 ± 0.0052) | 2.094 ± 0.002 (2.091 ± 0.0047) | 2.092 ± 0.002 (2.099 ± 0.0033) | 2 (2) | 100% (100%) | 0.25±0.07, -4.2±2.5 (-2.18±0.48, -0.6±1.1) |
| L04-B02-T1 | [3000, 10000] | 0.749 ± 0.0028 (0.791 ± 0.016) | 2.070 ± 0.002 (2.077 ± 0.0033) | 2.071 ± 0.0018 (2.079 ± 0.0036) | 2 (2) | 100% (100%) | -0.05±0.05, -5.1±1.7 (-9.15±0.71, 1.1±1.3) |
| L04-B01-T1 | [3550, 10000] | 0.713 ± 0.0082 (0.836 ± 0.01) | 2.045 ± 0.004 (2.065 ± 0.0049) | 2.043 ± 0.0024 (2.067 ± 0.0037) | 2 (2) | 100% (100%) | -1.38±0.09, 3.9±1.7 (-9.89±0.83, -15.3±3.2) |
| L04-B00-T1 | [4400, 10000] | 0.743 ± 0.024 (0.895 ± 0.019) | 2.020 ± 0.0047 (2.047 ± 0.0033) | 2.020 ± 0.007 (2.047 ± 0.0044) | 2 (2) | 100% (100%) | -3.28±0.14, -6.5±4.2 (-5.04±0.75, -11.4±3.2) |
| K-P04B03-E1-T1 | [5200, 10000] | 0.511 ± 0.044 (0.299 ± 0.0039) | 2.046 ± 0.0061 (1.696 ± 0.022) | 2.031 ± 0.015 (1.743 ± 0.028) | 2 (2) | 99% (33%) | 14.45±0.21, 8.3±1.6 (8.33±2.19, -1.6±6.9) |
| K-P04B03-E03-T1 | [5200, 10000] | 0.00112 ± 0.001 (0.164 ± 0.0013) | 0.085 ± 0.024 (1.299 ± 0.029) | 0.077 ± 0.025 (1.279 ± 0.024) | 0 (1) | 94% (35%) | -27.65±6.91, 1.9±0.4 (-7.02±4.33, -33.8±6.6) |
| K-P04B05-E1-T1 | [3650, 10000] | 0.585 ± 0.0022 (0.458 ± 0.057) | 2.163 ± 0.004 (2.088 ± 0.043) | 2.163 ± 0.0047 (2.082 ± 0.045) | 2 (2) | 89% (91%) | 0.05±0.08, -1.4±1.1 (29.09±1.04, -2.0±2.0) |
| K-P04B05-E03-T1 | [2700, 10000] | 0.58 ± 0.0023 (0.52 ± 0.046) | 2.173 ± 0.0038 (2.129 ± 0.043) | 2.168 ± 0.0036 (2.123 ± 0.029) | 2 (2) | 85% (87%) | -0.38±0.08, 10.0±2.1 (23.53±2.15, -1.8±1.2) |
| K-P04B05-E1-T2 | [5200, 10000] | 1.43e-07 ± 1.1e-07 (0.107 ± 0.0085) | 0.030 ± 0.0029 (0.950 ± 0.034) | 0.027 ± 0.001 (0.920 ± 0.044) | 0 (1) | 100% (68%) | -0.24±0.06, 0.5±0.1 (-46.98±6.26, -163.2±38.4) |

**2d. A5 phase, A6 profile, A7 memory; in brackets: at the previous end**

| run | drift (1e-3 rad per R/vA) | rms Δφ₁(25) | frac >0.3 rad | half-period residual | even share | terraces: value(width) | blocks | τ_int c1² / c2² |
|---|---|---|---|---|---|---|---|---|
| L04-B08-T1 | 2.40±2.01 (5.11±4.58) | 0.979 (0.721) | 24% (30%) | 1.3% (5.8%) | 0.00% (0.08%) | +2.05(0.23) -2.03(0.24) | 23 | 209/7 (54/8) |
| L04-B07-T1 | 0.02±0.08 (0.01±0.12) | 0.013 (0.015) | 0% (0%) | 1.1% (2.2%) | 0.00% (0.01%) | +3.82(0.31) -3.86(0.29) | 18 | 225/9 (501/8) |
| L04-B06-T1 | 0.01±0.05 (-0.00±0.13) | 0.008 (0.009) | 0% (0%) | 1.4% (3.1%) | 0.00% (0.02%) | +3.79(0.30) -3.80(0.30) | 7 | 402/24 (121/25) |
| L04-B05-T1 | -0.03±0.05 (0.01±0.08) | 0.009 (0.006) | 0% (0%) | 0.4% (2.7%) | 0.00% (0.02%) | +2.07(0.93) -2.07(0.91) | 26 | 123/10 (185/6) |
| L04-B04-T1 | -0.01±0.02 (-0.00±0.03) | 0.006 (0.006) | 0% (0%) | 1.2% (6.1%) | 0.00% (0.09%) | +2.04(0.91) -2.04(0.93) | 27 | 150/81 (521/254) |
| L04-B03-T1 | -0.00±0.01 (-0.00±0.04) | 0.005 (0.004) | 0% (0%) | 1.8% (1.1%) | 0.01% (0.00%) | +2.04(0.78) -2.03(0.79) | 9 | 472/84 (61/7) |
| L04-B02-T1 | -0.00±0.01 (-0.01±0.03) | 0.003 (0.003) | 0% (0%) | 1.6% (5.1%) | 0.01% (0.06%) | +2.03(0.64) -2.03(0.61) | 28 | 123/47 (195/96) |
| L04-B01-T1 | 0.00±0.01 (0.00±0.02) | 0.003 (0.003) | 0% (0%) | 3.7% (6.6%) | 0.03% (0.11%) | +2.02(0.36) -2.02(0.36) | 4 | 754/377 (150/15) |
| L04-B00-T1 | -0.00±0.01 (0.00±0.01) | 0.002 (0.002) | 0% (0%) | 2.1% (2.0%) | 0.01% (0.01%) | +2.01(0.23) -2.01(0.23) | 3 | 870/412 (84/9) |
| K-P04B03-E1-T1 | 0.00±0.02 (0.02±0.08) | 0.005 (0.007) | 0% (0%) | 11.3% (16.4%) | 0.32% (0.67%) | +2.01(0.23) -2.00(0.25) | 2 | 843/92 (63/21) |
| K-P04B03-E03-T1 | 7.56±2.69 (-0.00±0.10) | 0.237 (0.008) | 23% (0%) | 132.2% (19.2%) | 43.69% (0.92%) | +0.06(0.12) -0.03(0.18) -0.03(0.22) +0.00(0.11) -0.03(0.28) | 17 | 135/56 (25/17) |
| K-P04B05-E1-T1 | -0.02±0.05 (-0.04±0.07) | 0.009 (0.011) | 0% (0%) | 0.5% (26.2%) | 0.00% (1.71%) | +2.06(0.89) -2.06(0.90) | 37 | 86/15 (740/626) |
| K-P04B05-E03-T1 | -0.02±0.04 (0.00±0.07) | 0.009 (0.010) | 0% (0%) | 1.8% (4.6%) | 0.01% (0.05%) | +2.07(0.90) -2.07(0.88) | 39 | 91/18 (379/215) |
| K-P04B05-E1-T2 | -2.24±0.50 (-0.07±0.23) | 0.063 (0.029) | 0% (0%) | 49.2% (8.9%) | 6.06% (0.20%) | +0.02(0.08) +0.01(0.04) +0.03(0.07) +0.02(0.25) -0.02(0.09) -0.01(0.07) -0.02(0.16) | 6 | 386/698 (141/8) |

**2e. FINAL lines (verbatim)**

```
L04-B08-T1: window [300, 10000] (9700; MSER Q 300 dBx 300 ln|c1|^2 300), tau_int 209 (x46.4), drift z Q 1.1 dBx 1.6, switches 23: settled; FINAL (outcome saturated)
L04-B07-T1: window [1650, 10000] (8350; MSER Q 1550 dBx 1550 ln|c1|^2 1650), tau_int 225 (x37.1), drift z Q -2.0 dBx -3.6, switches 0: not settled (max_y dBx drift z -3.6, change -0.126); FINAL (cap 10000 reached; outcome not settled (cap))
L04-B06-T1: window [3650, 10000] (6350; MSER Q 450 dBx 300 ln|c1|^2 3650), tau_int 402 (x15.8), drift z Q 2.9 dBx 1.3, switches 0: not settled (memory: window 6350 = 15.8 tau_int (tau 402) < 20 tau); FINAL (cap 10000 reached; outcome not settled (cap))
L04-B05-T1: window [3500, 10000] (6500; MSER Q 3500 dBx 3200 ln|c1|^2 3450), tau_int 123 (x53.0), drift z Q -0.1 dBx -1.1, switches 0: settled; FINAL (outcome saturated)
L04-B04-T1: window [1800, 10000] (8200; MSER Q 1650 dBx 1700 ln|c1|^2 1800), tau_int 150 (x54.7), drift z Q -0.8 dBx 1.3, switches 0: settled; FINAL (outcome saturated)
L04-B03-T1: window [1200, 10000] (8800; MSER Q 1200 dBx 300 ln|c1|^2 700), tau_int 472 (x18.6), drift z Q 3.8 dBx -0.8, switches 0: not settled (memory: window 8800 = 18.6 tau_int (tau 472) < 20 tau); FINAL (cap 10000 reached; outcome not settled (cap))
L04-B02-T1: window [3000, 10000] (7000; MSER Q 1150 dBx 300 ln|c1|^2 3000), tau_int 123 (x56.7), drift z Q -1.3 dBx 0.1, switches 0: settled; FINAL (outcome saturated)
L04-B01-T1: window [3550, 10000] (6450; MSER Q 3350 dBx 300 ln|c1|^2 3550), tau_int 754 (x8.6), drift z Q -3.4 dBx -0.7, switches 0: not settled (memory: window 6450 = 8.6 tau_int (tau 754) < 20 tau); FINAL (cap 10000 reached; outcome not settled (cap))
L04-B00-T1: window [4400, 10000] (5600; MSER Q 3050 dBx 300 ln|c1|^2 4400), tau_int 870 (x6.4), drift z Q -5.1 dBx -0.8, switches 0: not settled (memory: window 5600 = 6.4 tau_int (tau 870) < 20 tau; Q drift z -5.1, -12%); FINAL (cap 10000 reached; outcome not settled (cap))
K-P04B03-E1-T1: window [5200, 10000] (4800; MSER Q 500 dBx 5200 ln|c1|^2 2550), tau_int 843 (x5.7), drift z Q 4.3 dBx 5.3, switches 0: not settled (memory: window 4800 = 5.7 tau_int (tau 843) < 20 tau; Q drift z 4.3, +29%); FINAL (cap 10000 reached; outcome not settled (cap))
K-P04B03-E03-T1: window [5200, 10000] (4800; MSER Q 5200 dBx 5200 ln|c1|^2 5200), tau_int 232 (x20.7), drift z Q -1.2 dBx -1.5, switches 0: settled; FINAL (outcome saturated)
K-P04B05-E1-T1: window [3650, 10000] (6350; MSER Q 3650 dBx 3100 ln|c1|^2 3600), tau_int 86 (x74.2), drift z Q 1.1 dBx -0.0, switches 0: settled; FINAL (outcome saturated)
K-P04B05-E03-T1: window [2700, 10000] (7300; MSER Q 2650 dBx 2700 ln|c1|^2 2650), tau_int 91 (x79.8), drift z Q -2.5 dBx -2.0, switches 0: settled; FINAL (outcome saturated)
K-P04B05-E1-T2: window [5200, 10000] (4800; MSER Q 5200 dBx 5200 ln|c1|^2 5200), tau_int 386 (x12.4), drift z Q -0.6 dBx -5.2, switches 0: not settled (memory: window 4800 = 12.4 tau_int (tau 386) < 20 tau); FINAL (cap 10000 reached; outcome not settled (cap))
```

A8 rules at t = 1e4: [('stationarity-2 (2026-12-15)', 'frozen in the run')]; at the previous ends (Stage A outputs of 15 Dec 00:04): [('stationarity-1 (2026-12-14)', 'module defaults')].

## 3. Level changes

Rule: the 50-R/v_A running median leaves level ± 0.5 and stays beyond for ≥ 300. First level: median over the first 300.
Figures `fig3_levels_<run>.png`; 500-R/v_A medians in `levels_chunks.csv`.

| run | first level | changes (t: from→to) | remark |
|---|---|---|---|
| L04-B08 | 4 | 175: 4→2, 2046: 2→1, 2411: 1→3, 4190: 3→2, 4631: 2→3, 4968: 3→1, 5456: 1→2, 6681: 2→3 | wanders over 1-4; below 2.5 again since 9868 (median 1.4, too short to count) |
| L04-B07 | 2 | 728: 2→3, 1373: 3→4 | then near 4 (3.8-4.1) |
| L04-B06 | 4 | none | 3.7-4.0 throughout |
| L04-B05 | 4 | 1373: 4→3, 3029: 3→2 | gradual fall; 2.15-2.20 from 3500 on |
| L04-B04 | 3 | 1158: 3→2 | 2.10-2.14 from 2000 on |
| L04-B03, B02, B01, B00 | 2 | none | |
| K-P04B03-E1-T1 | 0 | 185: 0→1, 403: 1→2 | crosses 1.5 at 403 but stays at 1.6-1.8 until ~2500; ≥ 2.0 only from ~5500 |
| K-P04B03-E03-T1 | 1 | 4920: 1→0 | decayed |
| K-P04B05-E1-T1 | 1 | 376: 1→2 | |
| K-P04B05-E03-T1 | 1 | 1046: 1→2 | 1.3-1.6 until ~1500 |
| K-P04B05-E1-T2 | 1 | 3144: 1→0 | decayed |

The first "level" of a kick (first 300) includes its start-up. The rule assigns an integer to any value: 1.7 counts as 2.

## 4. The two decayed runs

Figures `fig4_decay_<run>.png`; every check: `decay_checks_<run>.csv`; state decomposition: `state_<run>.json`.

### 4.1-4.2 Shape of the decay

Three-phase fit (constant, then two exponential rates) to ln of 50-R/v_A means; rates and errors: log-linear fit with block bootstrap.

| | K-P04B03-E03-T1 | K-P04B05-E1-T2 |
|---|---|---|
| plateau (from 500): Q, ⟨max dBx⟩ | 0.161 ± 0.002, 1.28 ± 0.02 (to 2175) | 0.119 ± 0.004, 1.01 ± 0.05 (to 1325) |
| slow decline of Q | from 2175, rate (5.2 ± 0.1)e-4 | from 1325, rate (6.5 ± 0.2)e-4 |
| slow decline of max dBx | from 2475, rate (4.3 ± 0.3)e-4 | from 1625, rate (4.2 ± 0.4)e-4 |
| level 1→0 (section 3) | 4920 | 3144 |
| collapse of Q | from 4875, rate (3.1 ± 0.2)e-3 | from 3725, rate (7.5 ± 0.3)e-3 |
| collapse of max dBx | from 5275, rate (2.0 ± 0.2)e-3 | from 3775, rate (3.7 ± 0.3)e-3 |
| Q < 1e-3 (50-R/v_A mean) from | 5800 | 4150 |

So neither a pure exponential nor a sudden drop from a steady plateau: ~2400-2700 of slow decline (Q falls by a factor of 4-5), then
a collapse 6-12 times faster. In E03-T1 the last drop of Q, from ~3e-3 to ~1e-5, takes only ~250, faster than the fitted collapse.
Afterwards Q changes sign at the 1e-6 to 1e-7 level and dBx freezes at 0.05 and 0.02.

### 4.3 Why the decay checks did not fire

100 checks per run, all verdict "none".

- **"decayed"** needs E_turb < 1e-3 E_turb(50). The smallest ratio over all checks was 0.330 and 0.117, so this never came close.
- **"decaying"** needs a slope below -3σ, a rate ≥ ln2/500 = 1.39e-3, max dBx < 0.5 over the last 500, and two checks in a row:

| phase | E03-T1 (κ_β 0.1) | E1-T2 (κ_β 0.2) | what blocked it |
|---|---|---|---|
| plateau, slow decline | to 5000 (+ 5500, 5600) | to 3700 (except 2200, 2300) | rate too small (~5e-4) and dBx ≥ 0.5, often the slope test too |
| collapse | 5100-5400, 5700, 5800 | 2200, 2300, 3800-4200 | rate and slope pass; dBx ≥ 0.5 somewhere in the last 500 |
| **one check** | **5900** (3.0e-3 ± 0.4e-3, dBx 0.39) | **4300** (2.9e-3 ± 0.5e-3, dBx 0.36) | all conditions hold; the persistence rule needs two |
| after | 6000-10000 | 4400-10000 | E_turb is flat: rate too small |

The window between "streamer gone" and "E_turb flat" was one check long in both runs.

**What holds E_turb up.** Energy of the last state (it agrees with the energy diagnostic to ≤ 2e-6, relative):

| t = 1e4 | E03-T1 | E1-T2 |
|---|---|---|
| E | 0.1504 | 0.2494 |
| by field Φ / Ψ / δB∥ / u∥ | 0.3 / 1.5 / **97.0** / 1.1 % | 0.2 / 0.3 / **98.7** / 0.8 % |
| k_x ≠ 0; k_y = 0; k_z = 0 | 99.5 %; 98.0 %; 99.997 % | 99.9 %; 99.2 %; 99.997 % |
| δB∥ at k_y = k_z = 0 | 97.0 % | 98.7 % |
| **largest mode: δB∥, k_x = ±0.5, k_y = k_z = 0** | **95.0 %** | **97.1 %** |
| next: δB∥, k_x = ±1.5 (k_y = k_z = 0) | 0.9 % | 1.0 % |

The survivor is a box-scale δB∥(x) profile. At k_y = k_z = 0 it has no parallel or curvature term, and hyperdissipation at k_x = 0.5
is ~1.6e-13, so nothing damps it: it changed by -0.5 % and -0.8 % over t = 8000-10000. It grew during the collapse (E1-T2: 0.11 →
0.28). E_turb = E - E_line removes only the k_x = k_z = 0 line, so this mode stays in (Stage A's E_xline).

**The reference E_turb(50) is also poor for kicks:** 0.45 and 1.66, against 4.3 and 6.4 on the plateau, because the kick energy is gone
by t = 50 and turbulence has not grown yet. This is secondary: relative to the plateau the ratio would still end at 0.035 and 0.039.

### 4.4 Proposal (no code changed)

Late-decay test at every check with t ≥ 500, over the last 300 R/v_A. "decayed" if all three hold:

- mean Q < 1e-2 × its largest 300-R/v_A mean so far (from t = 500);
- mean of **E_turb - E_xline** < 1e-2 × its largest 300-R/v_A mean so far;
- max dBx < 0.5 throughout (with dBx ≥ 0.5: keep the existing fossil hold of 300).

Tested at every check of all 14 pilot and 52 prod4 runs (`late_rule.csv`):

| | fires at | smallest Q ratio | smallest energy ratio |
|---|---|---|---|
| K-P04B03-E03-T1 | 6100 | 4e-8 | 5.0e-4 |
| K-P04B05-E1-T2 | 4400 | 2e-7 | 2.3e-4 |
| 12 live pilot runs | never | 0.39 (L04-B08) | 0.43 (L04-B08) |
| 52 prod4 runs | never | 0.016 (P09B02-T1) | 0.20 (P04B09-T2) |

- No false positive. The energy condition has a margin of 20 on both sides; the Q condition alone is close for prod4's quiet runs (0.016
  against 0.01), so both should be required.
- An **absolute** threshold (Q < 1e-3, dBx < 0.5) must not be used: it fires at 500 in 10 prod4 runs at κ_P indices P08-P10, which have
  Q ~ 1e-7 to 1e-5 but steady energy.
- Cost saved here: 1.6 + 4.9 = 6.5 GPU-h (H200).
- Limits: only two decays tested; peaks count from t = 500, so a run dead before 500 still depends on the existing rule, which should also
  use E_turb - E_xline.

**A second gap: the drift tests.** K-P04B03-E03-T1 passed as "settled" although Q fell by 10⁴ between the halves (2.2e-3 → 1.5e-7,
change -200 %): the decay inflates the error of the first half, so z = -1.2 passes |z| ≤ 3. Suggestion: also fail if |relative change| > 50 %
(largest among the 12 live runs: 29 %). All three MSER points were at their cap (5200), which could be a warning too.

**How the outcome should read.** K-P04B03-E03-T1: verdict "decayed", t_decay 6100 (rule), n = none instead of 0, Q ≈ 0, with the
plateau kept as a transient: level near 1 (⟨max dBx⟩ 1.28, Q 0.161, t = 500-2175). K-P04B05-E1-T2: "decayed", t_decay 4400, plateau 1.01,
Q 0.119, t = 500-1325. As they stand, summary.csv and figures C1-C4 show them as points with n = 0.

## 5. The not-settled runs

Figure `fig5_notsettled.png`. Odds: the run's series + 60 resampled continuations (joint 1000-R/v_A blocks from the second half of the A8
window), judged by the run's frozen rules. "steady": that half repeats; "trend": the linear trend over the window also goes on.
These are conditional on the model, not forecasts, and "steady" is too optimistic where τ_int approaches 1000 (B01, B00, K-P04B03-E1).

| run | failing test | why | odds +2000 steady / trend | odds +4000 steady / trend | GPU-h H200 +2000 / +4000 | recommendation |
|---|---|---|---|---|---|---|
| L04-B07 | dBx drift z -3.6, -0.126 | halves 4.03 → 3.91, with a dip at ~7800 | 85 % / 53 % | 60 % / 0 % | 4.5 / 8.9 | leave: a 3 % change in dBx, Q passes; usable as it is |
| L04-B06 | memory 15.8 τ (τ 402) | slow swings, 2\|c₁\| rising 3.83 → 4.06 since 6500 | 22 % / 0 % | 100 % / 0 % | 3.6 / 7.2 | +4000 if a settled value at κ_β 0.28 is needed |
| L04-B03 | memory 18.6 τ (τ 472) | only 640 short of 20 τ | 100 % / 100 % | 100 % / 97 % | 1.4 / 2.8 | **+2000** |
| L04-B01 | memory 8.6 τ (τ 754) | 2\|c₁\| still falls and 2\|c₃\| rises: τ measures a trend | 97 % / 0 % | 100 % / 0 % | 0.9 / 1.9 | +4000 is cheap, but unlikely to settle |
| L04-B00 | memory 6.4 τ (τ 870), Q -11.6 % | same trend, stronger; Q flat at 0.70 only since ~7000 | 2 % / 0 % | 100 % / 0 % | 0.9 / 1.7 | +4000: tests whether Q stays at 0.70 |
| K-P04B03-E1-T1 | memory 5.7 τ (τ 843), Q +29 % | still climbing towards L04-B03 | 0 % / 0 % | 18 % / 0 % | 1.5 / 3.0 | **+4000** for the end state; then 3000+ more to settle |
| K-P04B05-E1-T2 | memory 12.4 τ | decayed | - | - | 1.7 / 3.5 | none |

Disk: 0.30 GB per +2000 and 0.60 GB per +4000 for each run (state.nc is replaced). The two bold ones: 4.4 GPU-h, 0.9 GB. With B06, B01
and B00 at +4000: 15.2 GPU-h, 2.7 GB. Each needs `reopen --cap`, after the quota question in section 7 is settled. Nothing was submitted.

At low κ_β (B01, B00) max dBx is constant while the profile changes: the first harmonic falls and the third rises. The level test passes
long before the profile is steady.

## 6. T1 and T2 at κ_β = 0.2, kick E1

Figures `fig6_T1T2_overlay.png`, `fig6_T1T2_kz.png`; f_analyse output for both windows in `f_analyse/`.

- **They differ from the start.** Same seed (257) and energy, but `_init_kick` draws the phases in an array of shape (4, nz, nx, nk_y):
  with nz 512 instead of 256 most modes get other phases (Q(0) = +0.24 in T1, -0.18 in T2). E differs by > 10 % from t = 32 and by
  > 50 % from t = 96.
- **First level:** both rise at t ≈ 90-100. T2 settles near 1 (0.98 over 200-400, 1.06 over 500-1000) and leaves it only by decaying. T1 does
  not stop at 1: 1.65 over 200-400, 1.86 over 500-1000, then 2. During the rise T1 has a large second harmonic (2|c₂| 0.5-0.8 until ~2600;
  T2 ≈ 0.1), and 2|c₁| grows from 1.0 to 2.1 by t = 2900 while in T2 its median never exceeds ~0.95.
- **Resolution in k_z** (the late T2 window is already in the decline):

| | T1 500-1500 | T1 2000-3000 | T2 500-1500 | T2 2000-3000 |
|---|---|---|---|---|
| outer-third energy fraction in k_z | 6.6e-6 | 9.3e-6 | 1.5e-9 | 1.4e-10 |
| energy beyond k_z = 56 / total | 6.6e-6 | 9.3e-6 | 2.3e-5 | 4.0e-6 |
| pile-up in k_z (> 1 = rising) | 0.34 | 0.35 | 0.48 | 0.47 |
| k_z,rms at the dissipation scale (limit) | 17.0 (39.3) | 18.6 (39.3) | 15.4 (78.5) | 10.8 (78.5) |
| share of dissipation in k_z | 3 % | 4 % | < 0.5 % | < 0.5 % |

  T1 passes every f_analyse criterion, and in the early window its normalised spectrum stays close to T2's from k_z = 2 to 50. The k_z* criterion does
  not apply (γ = 0: linearly stable).
- **Conclusion:** T1 is resolved in k_z here, and nothing points to resolution as the cause of T2's decay; a different realisation near a
  basin boundary is the simpler reading. One pair cannot prove it. A clean test needs the same initial field on both grids (the T1 kick padded to
  nz 512) or a few seeds per tier.

## 7. Small checks

1. **Box.** Defaults in `flucs/src/flucs/systems/zpinch_fourier/zpinch_fourier.toml`, lines 2-4: Lx = 12.566370614359172 (4π), Ly = Lz =
   6.283185307179586 (2π). No segment sets them (0 of 1400 pilot, 0 of 771 prod4 input files). Outputs agree: k_x spacing 0.5 in the pilot
   (L04-B05, K-P04B05) and in prod4 (P04B09-T2, P10B00-T1), k_y and k_z spacing 1; output.kyenv.nc stores the same Lx, Ly, Lz. k_x present:
   0, ±0.5, ±1.0, ..., ±42.5 (171 values); k_y 0-42; |k_z| 0-85 (T1), 0-170 (T2).
2. **Old line verdicts.** `lines/L04.json` still has the scan's verdicts; B07, B06, B04, B03, B01 and B00 now read differently. Nothing acts on
   them: the line is "done", so `line-advance` returns at once (and it refuses reopened members); bisection never started (bracket none);
   `plan` reads neither line files nor outcomes; Stage A uses the line file only for the order of points. Two things to know: the "Lines:" block is
   misleading to read, and each member started from its donor at the donor's old end. L04-B04 in particular started from L04-B05 at t = 1500,
   on a level B05 later left.
3. **Disk.** `du -s -k ~` = 147 196 628 KiB = 140.4 GiB = 150.7 GB (taken after Stage A). `runs/subcrit_pilot`: 20.7 GiB. Against
   `DISK_QUOTA_GB` = 150, read as GiB (campaign.py's default): 9.6 GiB free, 4.6 after the 5 GiB reserve. **If the real quota is 150 decimal
   GB, it is exceeded by 0.7 GB.** RUNNING_FLUCS and the 15 Dec notes left this open.
4. **Noticed on the way:** `f_analyse.py` looks for segments named t + 4 digits, so it silently skips t10000. No effect here or on prod4; to be
   fixed (campaign-side code) before it is used on runs that reach 1e4.

Outputs of this task: `runs/review/pilot_1e4` 53 MiB (49 MiB of it the copy of the previous Stage A), `runs/analysis/subcrit_pilot` 304 MiB
(+209). Nothing was deleted.
