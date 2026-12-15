"""
stationarity.py -- statistics window and "settled" verdict of a subcritical run (rules agreed with Will 2026-12-14;
tasks/stageA_fixes_and_subcrit_rules_task.md section 0). Single source for zp_analysis (A7 memory times, A8) and the
subcritical assess of campaign.py; live copy ~/flucs_work/runs/tools/, repo copy zpinch_tools/tools/ (sync.sh).

Input series (the dict campaign.subcrit_series returns; zp_analysis builds the same keys):
    t0d, q      0d times and Q/Q_MHD (energy diagnostic)
    t, dbx      1d (zp_profiles) times and max_y dBbar_x(y)
    dbx1sq      |c_1(B)|^2 = |k_y Psi_{ky=1}|^2 of the mean line (B = dBbar_x = -d_y Psibar)
    c3abs       |c_3(B)| (optional: shape trend only)

Rules (RULES; every number below is a key there):
  window start  t_w = max(t_stat_min, MSER points of Q, of max_y dBx and of ln |c_1(B)|^2), each MSER point =
                zpinch_runtools.mser_truncation (MSER-b, White 1997; the code of the prod4 flux table, make_flux_table.py)
                on block means of `block` = 50 R/vA of the records from t_stat_min on (cap: half of that series);
  window        [t_w, t_end], t_end = the last time both the 0d and the 1d series reach;
  tests (all must pass for "settled"):
    length      t_end - t_w >= min_window (3000 R/vA);
    memory      t_end - t_w >= n_tau (20) x tau_int, tau_int = max(tau_int of Q, of |c_1(B)|^2) over the window,
                estimator memory_times (= Stage A A7: integral of the ACF to its first zero, on the native records);
                undefined tau_int (the ACF has no zero in the window) fails;
    drift_Q     halves of the window (zpinch_runtools.drift_z on the 0.1 grid, tau-corrected errors): |z| <= 3 or
                |relative change| <= 10 %;
    drift_dbx   the same for max_y dBx: |z| <= 3 or |change of the half means| <= 0.05;
    switches    running median of max_y dBx over `block` (records; centred; computed on the whole series, then cut
                to the window); a switch = a leg of more than `switch_level` (0.5) of that median between turning
                points (zig-zag count); a window with >= 1 switch is "intermittent" and needs >= min_switches (10).
  Extension (campaign.py): + ext (2000 R/vA) while a test fails, up to cap (3e4) -> "not settled (cap)".
  Reported, no rule: MSER points (and whether each hit its cap), quarter means of Q and max_y dBx with errors, shape
  trend = halves change (drift_z) of |c_1(B)|^2 and of |c_3(B)| / |c_1(B)|.
Run as a script: synthetic self-tests (python stationarity.py --selftest).
"""
import os
import sys

import numpy as np

RULES_VERSION = "stationarity-1 (2026-12-14)"
RULES = dict(t_init=1.0e4, block=50.0, min_window=3000.0, n_tau=20.0, drift_z=3.0, drift_rel_q=0.10,
             drift_abs_dbx=0.05, switch_level=0.5, min_switches=10, ext=2000.0, cap=3.0e4)
DT = 0.1                      # statistics grid (= two_state.DT, the outcome / assess grid)
LOG_FLOOR = 1e-6              # ln |c_1|^2 floored at LOG_FLOOR x median (|c_1| passing near 0 would dominate MSER)


def _zr():
    """zpinch_runtools (reference/curvy3d; the same path campaign._imports adds)."""
    p = os.path.expanduser("~/flucs_work/reference/curvy3d")
    if p not in sys.path:
        sys.path.insert(0, p)
    import zpinch_runtools
    return zpinch_runtools


_trapezoid = getattr(np, "trapezoid", None) or np.trapz     # NumPy 2 name, NumPy 1 fallback


# ============================================================================== memory times (Stage A A7 estimator)
def acf(x):
    """normalised autocorrelation rho(s) of the mean-subtracted series (FFT, zero-padded = linear, biased estimator;
    the estimator of zpinch_runtools.integrated_autocorr_time)."""
    x = np.asarray(x, float)
    n = len(x)
    y = x - x.mean()
    f = np.fft.rfft(y, n=2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n]
    return a / a[0] if a[0] > 0 else np.full(n, np.nan)


def memory_times(x, dt):
    """
    (tau_e, tau_int, T_star): tau_e = first time rho drops below 1/e (linear interpolation); tau_int = int_0^{T*} rho ds
    (trapezoid), T* = first zero crossing of rho (linear interpolation). Units of dt. nan if not reached.
    The Stage A A7 estimator (zp_analysis.stats imports it from here).
    """
    r = acf(x)
    if not len(r) or not np.isfinite(r[0]):
        return np.nan, np.nan, np.nan

    def first_below(level):
        i = np.flatnonzero(r < level)
        if not i.size or i[0] == 0:
            return np.nan, None
        i = int(i[0])
        s = (r[i - 1] - level) / (r[i - 1] - r[i])
        return (i - 1 + s) * dt, (i, s)
    te, _ = first_below(np.exp(-1.0))
    tz, ix = first_below(0.0)
    if ix is None:
        return te, np.nan, np.nan
    i, s = ix
    tint = (_trapezoid(r[:i], dx=dt) + 0.5 * (r[i - 1] + 0.0) * s * dt)    # trapezoid to the last positive record + piece
    return float(te), float(tint), float(tz)


def _sel(t, x, w0, w1):
    t, x = np.asarray(t, float), np.asarray(x, float)
    m = (t >= w0 - 1e-9) & (t <= w1 + 1e-9)
    return t[m], x[m]


def tau_int(t, x, w0, w1):
    """tau_int [time units] of x over [w0, w1] on its native records (memory_times; dt = median record spacing)."""
    tw, xw = _sel(t, x, w0, w1)
    if len(tw) < 10:
        return np.nan
    return memory_times(xw, float(np.median(np.diff(tw))))[1]


# ============================================================================== MSER window start
def mser_start(t, x, block=None, t_min=None):
    """
    MSER truncation time of the series x(t) (uniform records): zpinch_runtools.mser_truncation (MSER-b) on batch means
    of `block` time units (batch = round(block / record spacing) records), applied to the records with t >= t_min
    (default: all). Returns (time, capped): capped = the point reached MSER's cap (half the series: the transient may be
    longer). Fewer than 10 batches: MSER returns 0 -> the first record, not capped.
    """
    block = RULES["block"] if block is None else block
    t, x = np.asarray(t, float), np.asarray(x, float)
    if t_min is not None:
        m = t >= t_min - 1e-9
        t, x = t[m], x[m]
    if len(t) < 2:
        return (float(t[0]) if len(t) else np.nan), False
    b = max(1, int(round(block / float(np.median(np.diff(t))))))
    i0 = _zr().mser_truncation(x, batch=b)
    nb = len(x) // b
    capped = nb >= 10 and i0 // b >= int(0.5 * nb) - 1
    return float(t[i0]), bool(capped)


def log_c1sq(dbx1sq):
    """ln |c_1|^2 with the floor LOG_FLOOR x median (MSER input)."""
    y = np.asarray(dbx1sq, float)
    fl = LOG_FLOOR * max(float(np.median(y)), 1e-300)
    return np.log(np.maximum(y, fl))


def window_start(sr, t_stat_min, block=None):
    """latest MSER point of Q, max_y dBx and ln |c_1(B)|^2 (each from t_stat_min on), never before t_stat_min.
    Returns (t_w, {name: (time, capped)})."""
    pts = dict(Q=mser_start(sr["t0d"], sr["q"], block, t_stat_min),
               dbx=mser_start(sr["t"], sr["dbx"], block, t_stat_min),
               ln_c1sq=mser_start(sr["t"], log_c1sq(sr["dbx1sq"]), block, t_stat_min))
    tw = max([float(t_stat_min)] + [v[0] for v in pts.values() if np.isfinite(v[0])])
    return tw, pts


# ============================================================================== tests
def grid(w0, w1):
    return np.arange(w0, w1 + 1e-9, DT)


def halves(x):
    """(mean first half, mean second half) with the split of zpinch_runtools.drift_z (h = len // 2)."""
    x = np.asarray(x, float)
    h = len(x) // 2
    return float(np.mean(x[:h])), float(np.mean(x[h:]))


def drift_tests(sr, w0, w1, rules=None):
    """the halves tests on the 0.1 grid of [w0, w1]: Q (|z| <= drift_z or |rel| <= drift_rel_q) and max_y dBx
    (|z| <= drift_z or |change| <= drift_abs_dbx). zpinch_runtools.drift_z (tau-corrected errors of the half means)."""
    R = dict(RULES, **(rules or {}))
    zr = _zr()
    tg = grid(w0, w1)
    qg = np.interp(tg, sr["t0d"], sr["q"])
    dg = np.interp(tg, sr["t"], sr["dbx"])
    zq, rq = zr.drift_z(qg)
    zd, _ = zr.drift_z(dg)
    d1, d2 = halves(dg) if len(dg) > 1 else (np.nan, np.nan)
    q1, q2 = halves(qg) if len(qg) > 1 else (np.nan, np.nan)
    pq = bool(np.isfinite(zq) and (abs(zq) <= R["drift_z"] or abs(rq) <= R["drift_rel_q"]))
    pd = bool(np.isfinite(zd) and (abs(zd) <= R["drift_z"] or abs(d2 - d1) <= R["drift_abs_dbx"]))
    return dict(drift_Q=dict(z=zq, rel=rq, half_means=[q1, q2], ok=pq),
                drift_dbx=dict(z=zd, change=d2 - d1, half_means=[d1, d2], ok=pd))


def running_median(t, x, block=None):
    """centred running median over `block` time units (odd number of records, edges: nearest)."""
    from scipy.ndimage import median_filter
    block = RULES["block"] if block is None else block
    t, x = np.asarray(t, float), np.asarray(x, float)
    if len(t) < 3:
        return x.copy()
    n = max(1, int(round(block / float(np.median(np.diff(t))))))
    n += 1 - n % 2
    return median_filter(x, size=n, mode="nearest")


def zigzag(s, h):
    """number of legs of more than h between turning points of s (zig-zag filter), and the turning-point indices."""
    s = np.asarray(s, float)
    if not len(s):
        return 0, []
    n, d, piv = 0, 0, []
    lo = hi = s[0]
    ilo = ihi = 0
    e, ie = s[0], 0
    for i, v in enumerate(s):
        if d == 0:
            if v < lo:
                lo, ilo = v, i
            if v > hi:
                hi, ihi = v, i
            if v - lo > h:
                d, n, e, ie = 1, 1, v, i
                piv.append(ilo)
            elif hi - v > h:
                d, n, e, ie = -1, 1, v, i
                piv.append(ihi)
        elif d == 1:
            if v > e:
                e, ie = v, i
            elif e - v > h:
                piv.append(ie)
                d, n, e, ie = -1, n + 1, v, i
        else:
            if v < e:
                e, ie = v, i
            elif v - e > h:
                piv.append(ie)
                d, n, e, ie = 1, n + 1, v, i
    return n, piv


def switch_count(t, dbx, w0, w1, rules=None):
    """level switches of max_y dBx in [w0, w1] (running median over `block`, zig-zag legs > switch_level).
    Returns dict(switches, intermittent, range (max - min of the median in the window), ok)."""
    R = dict(RULES, **(rules or {}))
    t, dbx = np.asarray(t, float), np.asarray(dbx, float)
    s = running_median(t, dbx, R["block"])
    m = (t >= w0 - 1e-9) & (t <= w1 + 1e-9)
    sw = s[m]
    n, _ = zigzag(sw, R["switch_level"])
    rng = float(sw.max() - sw.min()) if sw.size else np.nan
    inter = n >= 1
    return dict(switches=int(n), intermittent=bool(inter), range=rng,
                ok=bool((not inter) or n >= R["min_switches"]))


def memory_ok(sr, w0, w1, rules=None):
    """window length vs n_tau x tau_int, tau_int = max(tau_int of Q, of |c_1(B)|^2) over [w0, w1] (memory_times)."""
    R = dict(RULES, **(rules or {}))
    tq = tau_int(sr["t0d"], sr["q"], w0, w1)
    tc = tau_int(sr["t"], sr["dbx1sq"], w0, w1)
    tau = max(tq, tc) if np.isfinite(tq) and np.isfinite(tc) else np.nan
    L = w1 - w0
    return dict(tau_Q=tq, tau_c1=tc, tau=tau, n_tau=(L / tau) if np.isfinite(tau) and tau > 0 else np.nan,
                need=R["n_tau"] * tau if np.isfinite(tau) else np.nan,
                ok=bool(np.isfinite(tau) and L >= R["n_tau"] * tau - 1e-9))


def quarter_means(t, x, w0, w1):
    """means +- errors (zpinch_runtools.mean_and_error) of x on the 0.1 grid of the four quarters of [w0, w1]."""
    zr = _zr()
    e = np.linspace(w0, w1, 5)
    out = []
    for a, b in zip(e[:-1], e[1:]):
        g = grid(a, b)
        if len(g) < 20:
            out.append([np.nan, np.nan])
            continue
        m, s, _, _ = zr.mean_and_error(np.interp(g, t, x))
        out.append([m, s])
    return out


def shape_trend(sr, w0, w1):
    """reported, no rule: halves change (drift_z) of |c_1(B)|^2 and of |c_3(B)| / |c_1(B)| over the window."""
    zr = _zr()
    tg = grid(w0, w1)
    out = {}
    c1 = np.interp(tg, sr["t"], sr["dbx1sq"])
    z, r = zr.drift_z(c1)
    out["c1sq"] = dict(z=z, rel=r, half_means=list(halves(c1)) if len(c1) > 1 else None)
    if sr.get("c3abs") is not None:
        rat = np.asarray(sr["c3abs"], float) / np.sqrt(np.maximum(np.asarray(sr["dbx1sq"], float), 1e-300))
        cr = np.interp(tg, sr["t"], rat)
        z, r = zr.drift_z(cr)
        out["c3_over_c1"] = dict(z=z, rel=r, half_means=list(halves(cr)) if len(cr) > 1 else None)
    return out


# ============================================================================== verdict
def assess_subcrit(sr, t_stat_min, rules=None):
    """
    the window and the "settled" verdict of a subcritical run (module docstring). Returns
    dict(settled, window [t_w, t_end], length, failing [test names], tests {length, memory, drift_Q, drift_dbx,
    switches}, mser {Q, dbx, ln_c1sq: [time, capped]}, quarters {Q, dbx}, shape, rules, rules_version).
    """
    R = dict(RULES, **(rules or {}))
    t_end = float(min(np.asarray(sr["t0d"])[-1], np.asarray(sr["t"])[-1]))
    tw, pts = window_start(sr, t_stat_min, R["block"])
    tw = min(tw, t_end)
    L = t_end - tw
    tests = dict(length=dict(value=L, need=R["min_window"], ok=bool(L >= R["min_window"] - 1e-6)))
    tests["memory"] = memory_ok(sr, tw, t_end, R)
    tests.update(drift_tests(sr, tw, t_end, R))
    tests["switches"] = switch_count(sr["t"], sr["dbx"], tw, t_end, R)
    failing = [k for k, v in tests.items() if not v["ok"]]
    return dict(settled=not failing, window=[tw, t_end], length=L, failing=failing, tests=tests,
                mser={k: [v[0], v[1]] for k, v in pts.items()},
                quarters=dict(Q=quarter_means(sr["t0d"], sr["q"], tw, t_end),
                              dbx=quarter_means(sr["t"], sr["dbx"], tw, t_end)),
                shape=shape_trend(sr, tw, t_end), rules=R, rules_version=RULES_VERSION)


def why(res):
    """one line: 'settled' or 'not settled (test: numbers; ...)'."""
    if res["settled"]:
        return "settled"
    T = res["tests"]
    txt = []
    for k in res["failing"]:
        v = T[k]
        if k == "length":
            txt.append(f"length {v['value']:.0f} < {v['need']:.0f}")
        elif k == "memory":
            txt.append(f"memory: window {res['length']:.0f} = {v['n_tau']:.1f} tau_int (tau {v['tau']:.0f}) < "
                       f"{res['rules']['n_tau']:g} tau" if np.isfinite(v["tau"]) else "memory: tau_int undefined (ACF "
                       "has no zero in the window)")
        elif k == "drift_Q":
            txt.append(f"Q drift z {v['z']:.1f}, {v['rel']:+.0%}")
        elif k == "drift_dbx":
            txt.append(f"max_y dBx drift z {v['z']:.1f}, change {v['change']:+.3f}")
        elif k == "switches":
            txt.append(f"intermittent, {v['switches']} switches < {res['rules']['min_switches']}")
    return "not settled (" + "; ".join(txt) + ")"


def _jsonable(x):
    """nan -> None, numpy -> python (for point.json / numbers.json)."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


jsonable = _jsonable


# ============================================================================== synthetic self-tests
def synth(kind, T=10000.0, seed=1):
    """synthetic series dicts (0d every 0.1, 1d every 1.0) for the tests: 'plateau', 'ramp', 'drift', 'two_few',
    'two_many'. AR(1) noise with tau ~ 20 R/vA on Q and |c_1|^2."""
    rng = np.random.default_rng(seed)
    t0 = np.arange(0.0, T + 1e-9, 0.1)
    t1 = np.arange(0.0, T + 1e-9, 1.0)

    def ar1(t, tau, sig):
        dt = t[1] - t[0]
        a = np.exp(-dt / tau)
        e = rng.normal(0, sig * np.sqrt(1 - a * a), len(t))
        y = np.empty(len(t))
        y[0] = rng.normal(0, sig)
        for i in range(1, len(t)):
            y[i] = a * y[i - 1] + e[i]
        return y
    q = 1.0 + ar1(t0, 20.0, 0.2)
    c1 = 4.0 * np.exp(ar1(t1, 20.0, 0.15))
    dbx = 3.0 + ar1(t1, 5.0, 0.15)
    if kind == "ramp":                 # ramp to t = 3000, then plateau
        f0, f1 = np.minimum(t0 / 3000.0, 1.0), np.minimum(t1 / 3000.0, 1.0)
        q = q * (0.2 + 0.8 * f0)
        c1 = c1 * (0.1 + 0.9 * f1)
        dbx = dbx * (0.3 + 0.7 * f1)
    elif kind == "drift":              # slow drift of Q (+50 % over the run) and dBx (+0.6)
        q = q * (1.0 + 0.5 * t0 / T)
        dbx = dbx + 0.6 * t1 / T
    elif kind in ("two_few", "two_many"):
        nsw = 4 if kind == "two_few" else 30
        edges = np.sort(rng.uniform(0, T, nsw))
        lev = (np.searchsorted(edges, t1) % 2).astype(float)
        dbx = dbx + 1.0 * lev
    return dict(t0d=t0, q=q, t=t1, dbx=dbx, dbx1sq=c1, c3abs=0.3 * np.sqrt(c1))


def selftest():
    res, ok = [], True

    def chk(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        res.append(f"{'PASS' if cond else 'FAIL'} {name} {info}")
    # memory_times on AR(1) (tau_int = int exp(-s/tau) ds to the first zero ~ tau)
    rng = np.random.default_rng(3)
    a = np.exp(-0.1 / 20.0)
    x = np.empty(200000)
    x[0] = 0
    e = rng.normal(0, 1, len(x))
    for i in range(1, len(x)):
        x[i] = a * x[i - 1] + e[i]
    _, ti, _ = memory_times(x, 0.1)
    chk("tau_int AR(1) tau 20", 14 < ti < 26, f"{ti:.1f}")
    # MSER on a ramp + plateau
    s = synth("ramp", seed=2)
    tm, cap = mser_start(s["t0d"], s["q"], t_min=0.0)
    chk("mser ramp(3000) Q", 2000 < tm < 3600 and not cap, f"{tm:.0f} capped {cap}")
    r = assess_subcrit(s, 300.0)
    chk("ramp: window starts after the ramp", r["window"][0] >= 2500, f"{r['window'][0]:.0f}  {why(r)}")
    s = synth("plateau", seed=4)
    r = assess_subcrit(s, 300.0)
    chk("plateau: settled", r["settled"], f"window {r['window'][0]:.0f}  {why(r)}")
    chk("plateau: memory n_tau > 20", r["tests"]["memory"]["n_tau"] > 20, f"{r['tests']['memory']['n_tau']:.0f}")
    s = synth("drift", seed=5)
    r = assess_subcrit(s, 300.0)
    chk("drift: not settled, drift fails", (not r["settled"]) and ("drift_Q" in r["failing"] or "drift_dbx" in r["failing"]),
        why(r))
    s = synth("two_few", seed=6)
    r = assess_subcrit(s, 300.0, rules=dict(block=50.0))
    chk("two-level, few switches: fails", "switches" in r["failing"], f"{r['tests']['switches']}  {why(r)}")
    s = synth("two_many", seed=7)
    w = switch_count(s["t"], s["dbx"], 300.0, s["t"][-1])
    chk("two-level, many switches: switch test passes", w["ok"] and w["switches"] >= 10, f"{w}")
    s = synth("plateau", seed=8)
    w = switch_count(s["t"], s["dbx"], 300.0, s["t"][-1])
    chk("single level: 0 switches", w["switches"] == 0 and w["ok"], f"{w}")
    n, _ = zigzag(np.array([0, 1, 0, 1, 0, 0.3, 0.1, 1.0]), 0.5)
    chk("zigzag count", n == 5, f"{n}")
    print("\n".join(res))
    print(f"stationarity selftest: {sum(x.startswith('PASS') for x in res)} PASS {sum(x.startswith('FAIL') for x in res)} FAIL")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
