"""
Windows, means with errors, block statistics, histograms, autocorrelation and phase statistics.

Statistics grid (outcome / assess convention): tg = arange(t0, t1 + 1e-9, two_state.DT = 0.1), every series linearly
interpolated onto it (np.interp), mean +- error from zpinch_runtools.mean_and_error (autocorrelation-corrected
standard error with Sokal's tau_int; the function used for the outcomes and the flux table).
"""
import numpy as np

from .env import mods


# ---------------------------------------------------------------- windows
def window_subcrit(cfg):
    """the statistics window of a subcritical run: point.json outcome.window (campaign.outcome)."""
    oc = cfg.get("outcome") or {}
    w = oc.get("window")
    return (float(w[0]), float(w[1])) if w else None


def window_prod4(t0d, q):
    """
    the prod4 statistics window, as campaign.assess / f_analyse.py --t0 auto: t_sat = f_analyse.t_saturation (first
    time Q/Q_MHD >= 0.5 x median of the second half), t_s = ceil((t_sat + campaign.T0_OFFSET) / 10) x 10, t_end =
    last 0d time. Returns (t_s, t_end, t_sat); t_s nan if never saturated.
    """
    m = mods()
    t_sat = m["fa"].t_saturation(t0d, q)
    t_s = float(np.ceil((t_sat + m["campaign"].T0_OFFSET) / 10.0) * 10.0) if np.isfinite(t_sat) else np.nan
    return t_s, float(t0d[-1]), float(t_sat)


def grid(w0, w1):
    """the 0.1 statistics grid of campaign.outcome / assess: arange(w0, w1 + 1e-9, two_state.DT)."""
    return np.arange(w0, w1 + 1e-9, mods()["ts"].DT)


def on_grid(tg, t, x):
    return np.interp(tg, t, x)


def mean_err(x):
    """(mean, error, tau_int [samples], n_eff): zpinch_runtools.mean_and_error."""
    return mods()["zr"].mean_and_error(np.asarray(x, float))


# ---------------------------------------------------------------- trend with block bootstrap
def trend(t, y, block=50.0, nboot=2000, seed=12345):
    """
    OLS slope of y vs t and its sigma from a moving-block bootstrap of the residuals: the algorithm of
    campaign.log_trend applied to y itself (log_trend fits ln y); blocks of `block` time units. tests/test_mirror.py
    checks trend(t, ln y) == campaign.log_trend(t, y) bit for bit. Returns (slope, sigma) (sigma nan if < 2 blocks).
    """
    t, ly = np.asarray(t, float), np.asarray(y, float)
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
    return slope, float(np.std(slope + res[idx] @ tc / stt, ddof=1))


def drift(t, phi):
    """
    mean drift rate of a phase: mean of the record increments (phi_{i+1} - phi_i) / (t_{i+1} - t_i) (= (phi_end -
    phi_start) / T for uniform records), error = zr.mean_and_error of the increment series. The increments of a
    drifting random walk are stationary, so this error is right; an OLS slope with a block bootstrap of its residuals
    (trend) underestimates it ~10x for a diffusive phase (residuals of a random walk are not stationary; found by
    tests/test_synthetic.py S1). Returns (rate, error).
    """
    r = np.diff(phi) / np.diff(t)
    m, e, _, _ = mean_err(r)
    return m, e


def block_bootstrap(x, L, func, nboot=1000, seed=12345):
    """sigma of func(x) from a moving-block bootstrap (blocks of L samples, concatenated to len(x); fixed seed)."""
    x = np.asarray(x)
    n = len(x)
    if n < 2 * L:
        return np.nan
    nb = int(np.ceil(n / L))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nboot):
        s = rng.integers(0, n - L + 1, size=nb)
        idx = (s[:, None] + np.arange(L)[None, :]).ravel()[:n]
        vals.append(func(x[idx]))
    return float(np.std(vals, ddof=1))


# ---------------------------------------------------------------- blocks
def block_edges(w0, w1, nblocks):
    e = np.linspace(w0, w1, nblocks + 1)
    return list(zip(e[:-1], e[1:]))


def block_mean_se(t, X, block):
    """
    mean over records and standard error from non-overlapping blocks of `block` time units: X (nt, ...) at times t;
    se = std(block means, ddof 1) / sqrt(n_blocks) (incomplete last block dropped). Returns (mean, se, n_blocks).
    """
    t = np.asarray(t, float)
    m = X.mean(axis=0)
    ib = np.floor((t - t[0]) / block + 1e-9).astype(int)
    nb = int(np.floor((t[-1] - t[0]) / block + 1e-9))
    if nb < 2:
        return m, np.full(m.shape, np.nan), nb
    bm = np.stack([X[ib == j].mean(axis=0) for j in range(nb)])
    return m, bm.std(axis=0, ddof=1) / np.sqrt(nb), nb


# ---------------------------------------------------------------- histograms
def near_integer_fractions(x, tol=0.25, nmax=None):
    """fraction of samples with |x - n| < tol for each integer n = 0..nmax (default ceil(max x))."""
    x = np.asarray(x, float)
    nmax = int(np.ceil(np.nanmax(x))) if nmax is None else nmax
    return {n: float(np.mean(np.abs(x - n) < tol)) for n in range(0, max(nmax, 0) + 1)}


# ---------------------------------------------------------------- autocorrelation / memory times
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
    """
    r = acf(x)
    if not np.isfinite(r[0]):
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
    tint = (np.trapz(r[:i], dx=dt) + 0.5 * (r[i - 1] + 0.0) * s * dt)     # trapezoid to the last positive record + piece
    return float(te), float(tint), float(tz)


# ---------------------------------------------------------------- phase statistics
def msd(t, phi, lags):
    """mean-square displacement <(phi(t + lag) - phi(t))^2> over all pairs in the series (uniform record spacing);
    lags in records. Returns array (len(lags),)."""
    phi = np.asarray(phi, float)
    return np.array([np.mean((phi[L:] - phi[:-L]) ** 2) if 0 < L < len(phi) else np.nan for L in lags])


def increments(t, phi, lag):
    """overlapping increments phi(t + lag) - phi(t) (lag in time units, nearest record count)."""
    dt = float(np.median(np.diff(t)))
    L = int(round(lag / dt))
    return phi[L:] - phi[:-L] if 0 < L < len(phi) else np.zeros(0)


def grid_windows(t, phi, length):
    """non-overlapping windows on the absolute grid [j length, (j+1) length] (the D1a kyenv windows, save_time 25)
    fully inside the record span: returns list of (t_a, t_b, end-to-end change, max - min within the window)."""
    out = []
    j0, j1 = int(np.ceil(t[0] / length - 1e-9)), int(np.floor(t[-1] / length + 1e-9))
    for j in range(j0, j1):
        a, b = j * length, (j + 1) * length
        m = (t >= a - 1e-6) & (t <= b + 1e-6)
        if m.sum() < 2:
            continue
        p = phi[m]
        out.append((a, b, float(np.interp(b, t, phi) - np.interp(a, t, phi)), float(p.max() - p.min())))
    return out
