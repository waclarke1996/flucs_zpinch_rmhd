#!/usr/bin/env python3
"""
Subcritical tooling, test 3 (rules part, CPU): campaign.decay_verdict / log_trend / _cap_may_advance on synthetic
E_turb(t), max_y dBx(t) series with known answers (module thresholds, no test overrides; reference E_turb(T_REF),
block-bootstrap trend sigma, DECAYING_MIN_RATE = ln 2 / 500, "decaying" only at two consecutive checks; "decayed"
without a max_y dBx condition but with the fossil hold (streamer at the current record: decayed also at t - 300), the
dBx guard kept in "decaying").
Copy: flucs/zpinch_tools/subcrit/subcrit_t3_rules.py.   Usage: python subcrit_t3_rules.py [CAMPAIGN_PY]
"""
import importlib.util
import os
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/flucs_work/flucs/zpinch_tools/stage4a/campaign.py")
spec = importlib.util.spec_from_file_location("campaign", path)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

rng = np.random.default_rng(1)
t = np.arange(0.0, 1001.0, 1.0)


def red(n, tau=10.0, sig=0.3):
    """AR(1) noise with correlation time tau (records), std sig."""
    a = np.exp(-1.0 / tau)
    x = np.zeros(n)
    e = rng.normal(0, sig * np.sqrt(1 - a * a), n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def sr(e, dbx, tt=None):
    return dict(t=t if tt is None else tt, E_turb=e, dbx=dbx, e_turb0=float(e[0]))


hdr = f"campaign.py {path}; T_REF {C.T_REF:g}, DECAYING_MIN_RATE {C.DECAYING_MIN_RATE:.4e}, BOOT_BLOCK {C.BOOT_BLOCK:g}"
print(f"INFO {hdr}; flucs HEAD {os.environ.get('FLUCS_HEAD', '?')}")


cases = []
lowb = np.full(t.size, 0.2)
# 1 fast exponential decay (E/E(50) = 5.5e-4 at t = 300): decayed at the first check, t_end = 300
cases.append(("exp decay rate 0.03, dBx 0.2, t_end 300", sr(10 * np.exp(-0.03 * t), lowb), 300, "decayed"))
# 2 same with a streamer (max dBx 0.6): "decayed" has no dBx condition (frozen mean-line streamer, Will 2026-12-07),
#   but the fossil hold (2026-12-08) needs the decayed condition also at t_end - 300: none at 300 (t = 0: no), decayed
#   at 1000 (t = 700: yes)
e2 = sr(10 * np.exp(-0.03 * t), np.full(t.size, 0.6))
cases.append(("exp decay rate 0.03, dBx 0.6, t_end 300 (fossil hold: not decayed at t = 0)", e2, 300, None))
cases.append(("exp decay rate 0.03, dBx 0.6, t_end 1000 (fossil hold: decayed at t = 700)", e2, 1000, "decayed"))
# 3 slow decay 0.004 (E/E0 = 0.13 at 500): not decayed; decaying at t_end = 500 (noise sigma 0.3, tau 10; fit 50..500)
slow = sr(10 * np.exp(-0.004 * t + red(t.size)), lowb)
cases.append(("slow decay rate 0.004 + red noise, t_end 500", slow, 500, "decaying"))
# 4 stationary red noise: none (at every t_end 500..1000 in steps of 100)
stat = sr(10 * np.exp(red(t.size)), lowb)
cases.append(("stationary red noise, t_end 500..1000", stat, [500, 600, 700, 800, 900, 1000], None))
# 5 decay to 1e-3 with max dBx 0.55 once inside the 200-window: decayed (no dBx condition in "decayed"; dBx 0.2 at the
#   current record: no fossil hold)
b = lowb.copy()
b[250] = 0.55
cases.append(("exp decay, one dBx = 0.55 at t = 250, t_end 300", sr(10 * np.exp(-0.03 * t), b), 300, "decayed"))
# 5b same series and dBx spike, "decaying" (dBx guard kept): with "decayed" switched off it is NOT "decaying"
#   (checked below with DECAY_FRAC = 0)
# 6 decay below 1e-3 E(50) by t = 100, then rising (slope > 0 over the whole last-200 window): not decayed
e6 = 10 * np.exp(-0.2 * t)
e6[t > 100] = e6[t == 100] * np.exp(0.001 * (t[t > 100] - 100))
cases.append(("below 1e-3 E(50) but rising over the last 200, t_end 300", sr(e6, lowb), 300, None))
# 7 kick-like: fast drop by 1e4 within 10 R/vA, then slow decay 0.01: E(300)/E(0) = 5.5e-6 (old reference: decayed),
#   E(300)/E(50) = 0.08 -> not decayed at 300; at 500 the fit (50..500) sees rate 0.01 >= ln2/500 -> decaying
e7 = 10 * np.exp(-np.log(1e4) * np.minimum(t, 10) / 10 - 0.01 * t)
cases.append(("fast drop x1e-4 by t = 10, then rate 0.01: reference E(50), t_end 300", sr(e7, lowb), 300, None))
cases.append(("fast drop x1e-4 by t = 10, then rate 0.01, t_end 500", sr(e7, lowb), 500, "decaying"))
# 8 fast drop x1e-2 by t = 10, then stationary red noise: the decaying fit starts at T_REF = 50 (a fit over 0..500
#   would see the drop): none at t_end 500
e8 = 10 * np.exp(-np.log(1e2) * np.minimum(t, 10) / 10 + red(t.size))
cases.append(("fast drop x1e-2 by t = 10, then stationary noise, t_end 500", sr(e8, lowb), 500, None))

nfail = 0
for name, s, tends, want in cases:
    for te in (tends if isinstance(tends, list) else [tends]):
        got, info = C.decay_verdict(s, te)
        ok = got == want
        nfail += not ok
        extra = "".join(f" {k} {info[k]:.3g}" for k in ("decay_ratio", "decay_slope", "trend_slope", "trend_sigma")
                        if k in info)
        print(f"{'PASS' if ok else 'FAIL'} {name} [t_end {te}]: got {got}, want {want};{extra}")

# persistence (Will 2026-12-06): decay_verdict_checked over check sequences (every 100 R/vA = default subcrit segment
#   length, 100..1000): "decaying" fires only at the second consecutive decaying check; "decayed" at once.
#   Want = (first check where decay_verdict alone fires, first check where decay_verdict_checked fires).
dip = 10 * np.exp(np.where(t < 400, 0, np.where(t < 500, -0.02 * (t - 400), -2 + 0.04 * np.clip(t - 500, 0, 50)))
                  + 0.02 * rng.normal(size=t.size))
checks = list(range(100, 1001, 100))
tl = np.arange(0.0, 1301.0, 1.0)
lr = np.where(t <= 350, np.log(200) - 0.03 * t, np.log(200) - 10.5 + 10.5 * np.clip(t - 350, 0, 100) / 100)
rev = np.exp(lr + np.where(t > 450, red(t.size), 0.0))
pers = [("exp decay rate 0.03 (decayed)", cases[0][1], (300, "decayed"), (300, "decayed")),
        ("slow decay 0.004 + red noise", slow, (500, "decaying"), (600, "decaying")),
        ("fast drop x1e-4, then rate 0.01", sr(e7, lowb), (500, "decaying"), (600, "decaying")),
        ("transient dip (rate 0.02 over 400..500, back by 550)", sr(dip, lowb), (500, "decaying"), (None, None)),
        ("stationary red noise", stat, (None, None), (None, None)),
        # frozen streamer (Will 2026-12-07/08): dBx = 3.7 throughout (line member), E_turb = 200 exp(-0.03 t): the
        #   decayed condition holds from t = 280.3 (ratio E(t)/E(50) < 1e-3); fossil hold 300 -> first check whose
        #   t - 300 >= 280.3: 600; rate 0.01: condition from t = 740.8 -> 1100. Without the streamer (dBx 0.2): 300, 800
        #   (grid and checks to 1300 for these four). Without the streamer the rate-0.01 series is "decaying" first
        #   (500 single, 600 with persistence: rate 0.01 >= ln 2 / 500)
        ("frozen streamer dBx 3.7, E 200 exp(-0.03 t)", sr(200 * np.exp(-0.03 * tl), np.full(tl.size, 3.7), tl),
         (600, "decayed"), (600, "decayed")),
        ("frozen streamer dBx 3.7, E 200 exp(-0.01 t)", sr(200 * np.exp(-0.01 * tl), np.full(tl.size, 3.7), tl),
         (1100, "decayed"), (1100, "decayed")),
        ("no streamer (dBx 0.2), E 200 exp(-0.03 t)", sr(200 * np.exp(-0.03 * tl), np.full(tl.size, 0.2), tl),
         (300, "decayed"), (300, "decayed")),
        ("no streamer (dBx 0.2), E 200 exp(-0.01 t)", sr(200 * np.exp(-0.01 * tl), np.full(tl.size, 0.2), tl),
         (500, "decaying"), (600, "decaying")),
        # revival: dBx 3.7 throughout; E_turb = 200 exp(-0.03 t) down to t = 350 (below 1e-3 E(50) from 280), back up
        #   (log-linear) to 200 by 450, then stationary noise: the decayed condition holds at 300 only -> never
        #   "decayed" with the hold; without the streamer (dBx 0.2) the same series is "decayed" at 300
        ("revival with streamer dBx 3.7 (down to t = 350, back by 450)", sr(rev, np.full(t.size, 3.7)), (None, None),
         (None, None)),
        ("revival without streamer (dBx 0.2)", sr(rev, lowb), (300, "decayed"), (300, "decayed"))]
for name, s_, want1, want2 in pers:
    cks = [c for c in range(100, int(s_["t"][-1]) + 1, 100)]
    got1 = next(((c, w) for c in cks for w in [C.decay_verdict(s_, c)[0]] if w), (None, None))
    got2, pend = (None, None), []
    for i in range(len(cks)):
        w, inf = C.decay_verdict_checked(s_, cks[:i + 1])
        pend += [cks[i]] if inf.get("decaying_pending") else []
        if w:
            got2 = (cks[i], w)
            break
    ok = got1 == want1 and got2 == want2
    nfail += not ok
    print(f"{'PASS' if ok else 'FAIL'} persistence, {name}: single check {got1}, two consecutive {got2} "
          f"(want {want1}, {want2}); pending at {pend}")
# the dBx guard stays in "decaying": with "decayed" switched off (DECAY_FRAC 0), case 5's series (dBx 0.55 at t = 250,
#   inside the fit window [50, 500]) is not "decaying" at t_end 500 (with dBx 0.2 it is), and the fossil streamer
#   series (dBx 3.7) is never "decaying"
keep = C.DECAY_FRAC
C.DECAY_FRAC = 0.0
g5 = C.decay_verdict(sr(10 * np.exp(-0.03 * t), b), 500)[0]
gf = [C.decay_verdict(sr(200 * np.exp(-0.01 * t), np.full(t.size, 3.7)), x)[0] for x in (500, 700, 1000)]
g5c = C.decay_verdict(sr(10 * np.exp(-0.03 * t), lowb), 500)[0]
C.DECAY_FRAC = keep
ok = g5 is None and gf == [None] * 3 and g5c == "decaying"
nfail += not ok
print(f"{'PASS' if ok else 'FAIL'} dBx guard kept in 'decaying' (decayed off): dBx 0.55 at t = 250 -> {g5} at 500 "
      f"(same series with dBx 0.2: {g5c}); dBx 3.7, rate 0.01 -> {gf} at 500 / 700 / 1000")
# check_times: SEG_OK end times of the validated segments, in segment order (unfinished segments skipped)
import tempfile  # noqa: E402
with tempfile.TemporaryDirectory() as d:
    for nm, tx in (("t0100", "100.0 x"), ("t0200", "200.0 x"), ("t0300", None)):
        os.makedirs(os.path.join(d, nm))
        if tx:
            open(os.path.join(d, nm, "SEG_OK"), "w").write(tx + "\n")
    ct = C.check_times(d)
nfail += ct != [100.0, 200.0]
print(f"{'PASS' if ct == [100.0, 200.0] else 'FAIL'} check_times from SEG_OK: {ct}")

# DECAYING_MIN_RATE: default ln 2 / 500; with it a smooth 1e-4 drift is not "decaying", 0.004 is; with 0 it would be
ok = abs(C.DECAYING_MIN_RATE - np.log(2) / 500) < 1e-15 and abs(C.T_REF - 50.0) < 1e-12 and C.BOOT_BLOCK >= 50.0 \
    and C.FOSSIL_HOLD == 300.0
nfail += not ok
print(f"{'PASS' if ok else 'FAIL'} defaults: DECAYING_MIN_RATE = ln 2 / 500 = {C.DECAYING_MIN_RATE:.6e}, "
      f"T_REF = {C.T_REF:g}, BOOT_BLOCK = {C.BOOT_BLOCK:g} R/vA, FOSSIL_HOLD = {C.FOSSIL_HOLD:g} R/vA")
# fossil hold bookkeeping (EARLY_STOP text): passed at 600 (also decayed at 300); blocked at 500 (not at 200)
_, ih = C.decay_verdict(sr(200 * np.exp(-0.03 * t), np.full(t.size, 3.7)), 600)
_, ib = C.decay_verdict(sr(200 * np.exp(-0.03 * t), np.full(t.size, 3.7)), 500)
txt = C.hold_text(ih)
ok = ih.get("hold_ok") is True and ih.get("t_hold") == 300.0 and txt == " fossil_hold=300 also_decayed_at=300" \
    and ib.get("hold_ok") is False and ib.get("t_hold") == 200.0 and C.hold_text(ib) == ""
nfail += not ok
print(f"{'PASS' if ok else 'FAIL'} fossil hold record: at 600 hold_ok {ih.get('hold_ok')} t_hold {ih.get('t_hold')} "
      f"EARLY_STOP suffix {txt!r}; at 500 hold_ok {ib.get('hold_ok')} t_hold {ib.get('t_hold')}")
default_rate = C.DECAYING_MIN_RATE
smooth = sr(np.exp(-1e-4 * t + 0.01 * red(t.size)), lowb)
for rate, s_, want in ((0.0, smooth, "decaying"), (np.log(2) / 500, smooth, None),
                       (np.log(2) / 500, slow, "decaying")):
    C.DECAYING_MIN_RATE = rate
    got, info = C.decay_verdict(s_, 500)
    nfail += got != want
    print(f"{'PASS' if got == want else 'FAIL'} DECAYING_MIN_RATE {rate:.2e}, series slope {info['trend_slope']:.2e}: "
          f"got {got}, want {want}")
C.DECAYING_MIN_RATE = default_rate

# log_trend (moving-block bootstrap): deterministic; white noise: sigma = the OLS formula within 15 %; fewer than two
# blocks -> sigma nan; calibration on stationary AR(1) windows (fraction with |slope| > 3 sigma; Gaussian 0.27 %)
tt = np.arange(451.0)
xw = rng.normal(0, 0.3, tt.size)
s1, g1 = C.log_trend(tt, np.exp(xw))
s2, g2 = C.log_trend(tt, np.exp(xw))
ok = s1 == s2 and g1 == g2 and np.isfinite(g1) and g1 > 0
nfail += not ok
print(f"{'PASS' if ok else 'FAIL'} log_trend bootstrap: repeatable and finite ({g1:.4e} == {g2:.4e})")
for tau in (0, 10, 25):           # calibration: mean bootstrap sigma vs the true spread of the slope (reported only)
    S, G = [], []
    for _ in range(200):
        x = rng.normal(0, 0.3, tt.size) if tau == 0 else red(tt.size, tau=float(tau))
        s_, g_ = C.log_trend(tt, np.exp(x), nboot=500)
        S.append(s_)
        G.append(g_)
    S, G = np.array(S), np.array(G)
    print(f"INFO log_trend calibration ({'white' if tau == 0 else f'AR(1) tau {tau}'} noise, 450 R/vA, 200 series): "
          f"<sigma_boot> / std(slope) = {G.mean() / S.std():.2f}; |slope| > 3 sigma_boot in {100 * np.mean(np.abs(S) > 3 * G):.1f} % "
          f"(Gaussian 0.27 %)")
_, g3 = C.log_trend(np.arange(0.0, 90.0), np.exp(rng.normal(0, 0.3, 90)))
nfail += not np.isnan(g3)
print(f"{'PASS' if np.isnan(g3) else 'FAIL'} log_trend: window 90 R/vA < 2 blocks -> sigma {g3}")
print("INFO (previous white-noise x sqrt(2 tau_int) formula: |slope| > 3 sigma in 7/400 = 1.8 % of AR(1) tau 10 windows)")
# false "decaying" on stationary noise with the full rule (3 sigma AND rate >= DECAYING_MIN_RATE), AR(1) tau 10 / 25
for tau in (10.0, 25.0):
    nf = n2 = 0
    for _ in range(200):
        s_ = sr(10 * np.exp(red(t.size, tau=tau)), lowb)
        nf += C.decay_verdict(s_, 500)[0] == "decaying"
        n2 += C.decay_verdict_checked(s_, [500, 600])[0] == "decaying"
    print(f"INFO full decaying rule on stationary AR(1) (tau {tau:g}, sd 0.3): {nf}/200 false 'decaying' at the single "
          f"check 500; {n2}/200 with persistence (checks 500 and 600)")

# cap rule of line-advance
cap = [(dict(slope=-1e-4, sigma=1e-4, dbx_mean=0.8), True), (dict(slope=-4e-4, sigma=1e-4, dbx_mean=0.8), False),
       (dict(slope=2e-4, sigma=1e-5, dbx_mean=0.8), True), (dict(slope=0.0, sigma=1e-4, dbx_mean=0.49), False)]
for tr, want in cap:
    got = C._cap_may_advance(dict(trend500=tr))
    nfail += got != want
    print(f"{'PASS' if got == want else 'FAIL'} cap may advance {tr}: {got}")
print(f"test 3 (rules): {nfail} FAIL")
sys.exit(1 if nfail else 0)
