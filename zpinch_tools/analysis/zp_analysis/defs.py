"""
Every derived quantity of Stage A. Normalisation: FLUCS box averages (DIAGNOSTICS.md §0); units main.tex §2
(t in R/v_A, delta B in rho_perp/R units, Phi/Psi in rho_perp^2 v_A/R). No curvy3d conversion factor anywhere.

Line coefficients (DIAGNOSTICS §8, zp_profiles): line_y[t, f, k] = X_f(k_x = 0, k_y, k_z = 0), f = 0 Phi, 1 Psi,
2 dBpar, 3 upar, k_y = 0..K_y; the (x, z)-averaged field is fbar(y) = X(0) + 2 Re sum_{k_y > 0} X e^{i k_y y}.
B(y, t) = dBbar_x(y, t) = -d_y Psibar: coefficient c_k(B) = -i k Psi_k; its k-th harmonic is 2|c_k| cos(k y + arg c_k)
(real-space amplitude 2 |c_k|, as campaign.outcome's streamer_trend definition). line_x: X_f(k_x, 0, 0), k_x both signs.
"""
import numpy as np

from .env import mods

KMAX_SERIES = 8          # harmonics k_y = 1..KMAX_SERIES kept as per-record series (c_k of all four fields)
FIELDS = ("Phi", "Psi", "dBpar", "upar")


def kidx(ky, k):
    """index of k_y = k in the line's ky array."""
    return int(np.argmin(np.abs(np.asarray(ky) - k)))


def e_line(line_y, ky, kb):
    """
    E_line = energy of the mean-field line k_x = k_z = 0 (all four fields, every k_y > 0), box average:
        E_line = sum_{k_y > 0} [k_y^2 (|Phi|^2 + |Psi|^2) + c |dBpar|^2 + |upar|^2],   c = 1 + 1/kappa_beta
    (w = 2 times the 1/2 of the per-mode energy, DIAGNOSTICS §0). Source: campaign.subcrit_series (the same
    expression, same order of operations, so the numbers are bit-identical; tests/test_mirror.py checks it).
    """
    L = line_y
    c = 1.0 + 1.0 / kb
    a2 = np.abs(L) ** 2
    pos = ky > 0
    return (ky[pos] ** 2 * (a2[:, 0, pos] + a2[:, 1, pos]) + c * a2[:, 2, pos] + a2[:, 3, pos]).sum(axis=1)


def e_turb(t1, t0, e0, eline):
    """E_turb = E - E_line, E (energy diagnostic, 0d) linearly interpolated to the 1d times: campaign.subcrit_series.
    Returns (E at the 1d times, E_turb)."""
    e_at = np.interp(t1, t0, e0)
    return e_at, e_at - eline


def e_xline(line_x, kx, kb):
    """
    energy of the x-line k_y = k_z = 0 (all four fields), box average. The k_y = 0 plane has weight w = 1 and both
    members of each (k_x, -k_x) pair are stored (DIAGNOSTICS §0, §8):
        E_xline = 1/2 sum_{k_x != 0, both signs} [k_x^2 (|Phi|^2 + |Psi|^2) + c |dBpar|^2 + |upar|^2].
    Part of E_turb (E_turb removes only the y-line). Source: per-mode energy, DIAGNOSTICS §0.
    """
    c = 1.0 + 1.0 / kb
    a2 = np.abs(line_x) ** 2
    nz = kx != 0
    return 0.5 * (kx[nz] ** 2 * (a2[:, 0, nz] + a2[:, 1, nz]) + c * a2[:, 2, nz] + a2[:, 3, nz]).sum(axis=1)


def coeff_B(line_y, ky):
    """c_k(B) = -i k_y Psi_k for every stored k_y (k_y = 0: 0). B = dBbar_x(y) = -d_y Psibar (DIAGNOSTICS §8)."""
    return -1j * ky[None, :] * line_y[:, 1, :]


def coeff_field(line_y, ky, name):
    """line coefficients c_k of a line quantity: 'B' (= dBx), 'Phi', 'Psi', 'dBpar', 'upar' (raw X_f)."""
    if name == "B":
        return coeff_B(line_y, ky)
    return line_y[:, FIELDS.index(name), :]


def harmonics(c, ky, kmax=KMAX_SERIES):
    """c_k for k = 1..kmax, shape (nt, kmax)."""
    return np.stack([c[:, kidx(ky, k)] for k in range(1, kmax + 1)], axis=1)


def dbx_extrema(dBx_y):
    """max_y B and min_y B per record on the run's y grid (ny points), from mean_profiles' dBx_y: campaign.subcrit_series
    (dbx = dBx_y.max(axis=1)); -min_y B is the depth of the negative plateau."""
    return dBx_y.max(axis=1), dBx_y.min(axis=1)


def dbx1sq(line_y, ky):
    """|dBx_{ky=1}|^2 = |k_y Psi_{ky=1}|^2 (= |c_1(B)|^2): campaign.subcrit_series, same expression."""
    i1 = int(np.argmin(np.abs(ky - 1.0)))
    return np.abs(ky[i1] * line_y[:, 1, i1]) ** 2


def streamer_phase(c1):
    """phi_1(t) = arg c_1(B), unwrapped along the record sequence (np.unwrap: jumps > pi taken as wraps). B's k_y = 1
    part is 2|c_1| cos(y + phi_1). Unwrap slips are possible where |c_1| passes near 0: see phase_slip_risk."""
    return np.unwrap(np.angle(c1))


def phase_slip_risk(c1, frac=0.1):
    """number of records with |c_1| < frac x median |c_1| (the phase there is ill-defined; unwrap may slip)."""
    a = np.abs(c1)
    return int(np.count_nonzero(a < frac * np.median(a)))


def align_shift(phi1):
    """shift delta(t) = -pi/2 - phi_1(t): y -> y + delta moves each record so that its k_y = 1 part of B becomes
    +2|c_1| sin y (coefficient c_1' = -i |c_1|)."""
    return -0.5 * np.pi - phi1


def shift_coeffs(line_y, ky, delta):
    """coefficients of f(y + delta(t)): X_k e^{i k delta}, per record (all fields)."""
    return line_y * np.exp(1j * ky[None, None, :] * np.asarray(delta)[:, None, None])


def profile(c, ky, n, L=2 * np.pi, deriv=0):
    """real-space values on y_i = i L / n of a line quantity with coefficients c (..., nky), k_y >= 0 stored
    (readers.line_to_real, half = True)."""
    rd = mods()["rd"]
    return rd.line_to_real(c, ky, L, n, deriv=deriv, half=True)


def sin_cos(c, ky, kmax=8):
    """<B>(y) = sum_k [a_k cos k y + b_k sin k y] (+ k = 0 term): a_k = 2 Re c_k, b_k = -2 Im c_k, k = 1..kmax."""
    ck = np.array([c[kidx(ky, k)] for k in range(1, kmax + 1)])
    return 2 * ck.real, -2 * ck.imag


def half_period_residual(prof):
    """R(y) = <B>(y) + <B>(y + L_y/2) on an even grid (exact index shift); returns (R, rms(R)/rms(<B>)).
    R = 2 x the even-k_y part of <B>."""
    n = len(prof)
    R = prof + np.roll(prof, -n // 2)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    return R, (rms(R) / rms(prof) if rms(prof) > 0 else np.nan)


def even_share(c, ky):
    """sum_{k even > 0} |c_k|^2 / sum_{k > 0} |c_k|^2 of a coefficient vector."""
    a2 = np.abs(c) ** 2
    pos = ky > 0
    ev = pos & (np.rint(ky).astype(int) % 2 == 0)
    tot = a2[pos].sum()
    return float(a2[ev].sum() / tot) if tot > 0 else np.nan


def terraces(y, prof, dprof, frac=0.10):
    """
    terrace table of a periodic profile: contiguous regions (periodic wrap) where |d_y <B>| < frac x max|d_y <B>|.
    Each: centre y, width, mean <B> over the region, min/max <B> in it. Evaluate on a fine grid (spectral, exact).
    """
    n = len(y)
    dy = y[1] - y[0]
    flat = np.abs(dprof) < frac * np.max(np.abs(dprof))
    if flat.all():
        return [dict(y_centre=float("nan"), width=float(n * dy), value=float(prof.mean()), vmin=float(prof.min()),
                     vmax=float(prof.max()))]
    start = int(np.flatnonzero(~flat)[0])           # rotate so that index 0 is not flat: no region crosses the seam
    f = np.roll(flat, -start)
    out, i = [], 0
    while i < n:
        if f[i]:
            j = i
            while j + 1 < n and f[j + 1]:
                j += 1
            idx = (np.arange(i, j + 1) + start) % n
            yc = (y[0] + ((i + j) / 2 + start) * dy) % (n * dy)
            out.append(dict(y_centre=float(yc), width=float((j - i + 1) * dy), value=float(prof[idx].mean()),
                            vmin=float(prof[idx].min()), vmax=float(prof[idx].max())))
            i = j + 1
        else:
            i += 1
    return sorted(out, key=lambda r: r["y_centre"])


def zero_crossings(y, prof, dprof):
    """zero crossings of a periodic profile (linear interpolation) and d_y <B> there (interpolated)."""
    n = len(y)
    dy = y[1] - y[0]
    out = []
    for i in range(n):
        a, b = prof[i], prof[(i + 1) % n]
        if (a > 0 and b <= 0) or (a < 0 and b >= 0):
            s = a / (a - b)
            yc = (y[i] + s * dy) % (n * dy)
            out.append(dict(y=float(yc), slope=float(dprof[i] + s * (dprof[(i + 1) % n] - dprof[i]))))
    return out


def coherence_k2(c2, phi1):
    """k_y = 2 phase coherence: streamer frame |<c_2 e^{-2 i phi_1}>|^2 / <|c_2|^2>, lab frame |<c_2>|^2 / <|c_2|^2>
    (averages over the records given). 1 = fixed phase (relative to the streamer / the box), 0 = random phase."""
    den = np.mean(np.abs(c2) ** 2)
    if den <= 0:
        return np.nan, np.nan
    return float(np.abs(np.mean(c2 * np.exp(-2j * phi1))) ** 2 / den), float(np.abs(np.mean(c2)) ** 2 / den)
