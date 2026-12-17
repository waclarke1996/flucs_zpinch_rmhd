"""
Stage A per run: A1 inventory / provenance, A2 time histories, A3 window statistics, A4 histograms, A5 streamer
phase, A6 streamer-frame profiles, A7 memory times, A8 stationarity (subcritical rules of stationarity.py)
(definitions: zpinch_docs/ANALYSIS.md, defs.py, stats.py, runs/tools/stationarity.py).

compute(run, opts)  -> D (arrays + JSON meta): the file-dependent part, cached in OUT/cache/stageA.npz, keyed by the
                       paths, sizes and mtimes of every file read, the window option, include_running, DEFS_VERSION
                       and the md5 of every code file (env.code_md5s: zp_analysis/*.py and the imported modules).
numbers(D)          -> dict of every reported scalar (value, error, window, unit, source).
write(run, D, N, out, opts) -> figs/, data/, numbers.json, README.txt.
"""
import json
import os
import sys

import numpy as np

from . import defs, figs, io, stats
from . import DEFS_VERSION
from .env import code_md5s, mods, provenance_code

SE_BLOCK = 50.0          # R/vA: minimum block length of the A6 standard errors; used: max(SE_BLOCK, 2 tau_int(|c_1(B)|^2))
SE_MIN_BLOCKS = 10       # fewer blocks than this: A6 errors flagged (unreliable)
N_BLOCKS = 4             # A6 blocks of the window
N_FINE = 1024            # y grid for terraces / zero crossings (spectral evaluation of the averaged profile)
KMAX_A6 = 8
MSD_FIT = (1.0, 25.0)    # R/vA: lag range of the MSD fit (diffusivity, exponent)
PHASE_LAGS = (5.0, 25.0)
PHASE_JUMP = 0.3         # rad
KYENV_WIN = 25.0         # D1a kyenv window (save_time 25)
LINE_NAMES = ("Phi", "Psi", "dBpar", "upar", "B")


# =============================================================================================== compute (cached)
def compute(run, opts):
    run = os.path.abspath(run)
    cfg = io.read_point(run)
    kind = io.run_kind(cfg)
    segs, notes = io.select_segments(run, opts.get("include_running", False))
    segs = io.validate_running(segs, notes)
    if not segs:
        raise RuntimeError(f"{run}: no segment to read")
    p0 = io.paths(segs, "0d")
    p1 = io.paths(segs, "1d")
    extra_files = [os.path.join(run, f) for f in ("point.json", "assess.log", "EARLY_STOP", "FINAL")
                   if os.path.exists(os.path.join(run, f))]
    extra_files += [os.path.join(s["dir"], "SEG_OK") for s in segs if s["ok"]]
    key = io.files_key(p0 + p1 + extra_files, dict(window=opts.get("window"), defs=DEFS_VERSION, code=code_md5s(),
                                                   include_running=bool(opts.get("include_running"))))
    cpath = os.path.join(opts["outdir"], "cache", "stageA.npz")
    if not opts.get("force"):
        D = io.cache_load(cpath, key)
        if D is not None:
            D["meta"] = json.loads(str(D.pop("meta_json")))
            D["meta"]["cache"] = "hit"
            return D
    inv = io.inventory(run, segs, notes)
    dims = io.read_toml_dims(segs[0]["dir"])
    r0, _ = io.read_0d(segs, notes)
    # ---- window
    if opts.get("window"):
        w0, w1 = opts["window"]
        wsrc = "--window override"
        t_sat = np.nan
    elif kind == "subcrit":
        w = stats.window_subcrit(cfg)
        if w:
            (w0, w1), wsrc, t_sat = w, "point.json outcome.window", float((cfg.get("outcome") or {}).get("t_sat", np.nan))
        else:            # no outcome yet (running): campaign.outcome's rule for a non-decay verdict without t_s
            c = mods()["campaign"]
            w1 = float(r0["t0"][-1])
            w0 = max(cfg.get("subcrit", {}).get("t_stat_min", 0.0), w1 - c.DECAYING_WIN)
            wsrc, t_sat = "no outcome yet: max(t_stat_min, t_end - 500) (campaign.outcome fallback)", np.nan
    else:
        w0, w1, t_sat = stats.window_prod4(r0["t0"], r0["Q"])
        wsrc = "assess rule: t_s = ceil((t_sat + 50) / 10) x 10, t_end = last 0d time"
    r1, _ = io.read_1d(segs, int(cfg["nx"]), int(cfg["ny"]), dims["Lx"], dims["Ly"])
    lo = max(float(r0["t0"][0]), float(r1["t1"][0]))
    hi = float(r0["t0"][-1]) if kind == "prod4" else float(r1["t1"][-1])     # the series each window is defined on
    if float(r1["t1"][-1]) < w1 - 1.0 - 1e-6:
        notes.append(f"1d data end at {float(r1['t1'][-1]):g} before the window end {w1:g}")
    if np.isfinite(w0) and (w0 < lo - 1e-6 or w1 > hi + 1e-3):     # never extrapolate: clip, and say so
        notes.append(f"window [{w0:g}, {w1:g}] clipped to the data [{max(w0, lo):g}, {min(w1, hi):g}]")
        w0, w1 = max(w0, lo), min(w1, hi)
    t1, ky, L = r1["t1"], r1["ky"], r1["line_y"]
    kb = float(cfg["kb"])
    eline = defs.e_line(L, ky, kb)
    e_at, eturb = defs.e_turb(t1, r0["t0"], r0["E0"], eline)
    dmax, dmin = defs.dbx_extrema(r1["dBx_y"])
    D = dict(t0=r0["t0"], Q=r0["Q"], E0=r0["E0"], dt=r0["dt"], t1=t1, ky=ky, kx=r1["kx"], E_at=e_at, E_line=eline,
             E_turb=eturb, E_xline=defs.e_xline(r1["line_x"], r1["kx"], kb), dbx_max=dmax, dbx_min=dmin,
             dbx1sq=defs.dbx1sq(L, ky))
    for k in r0:
        if k.startswith("sc_") or k == "E_kx0":
            D[k] = r0[k]
    for name in LINE_NAMES:
        D["c_" + name] = defs.harmonics(defs.coeff_field(L, ky, name), ky)       # (nt, 8)
    phi1 = defs.streamer_phase(D["c_B"][:, 0])
    D["phi1"] = phi1
    # ---- A6 (needs every k of every record in the window)
    m = (t1 >= w0 - 1e-9) & (t1 <= w1 + 1e-9)
    if m.sum() >= 4:
        tw = t1[m]
        Lw = L[m]
        # block length of the A6 errors: max(SE_BLOCK, 2 tau_int(|c_1(B)|^2) over the window) (A7 estimator); tau_int
        # undefined (no ACF zero in the window): a quarter of the window (4 blocks, flagged)
        tau1 = mods()["st"].memory_times(np.abs(D["c_B"][m, 0]) ** 2, float(np.median(np.diff(tw))))[1] \
            if m.sum() > 20 else np.nan
        se_block = max(SE_BLOCK, 2.0 * tau1) if np.isfinite(tau1) else max(SE_BLOCK, (w1 - w0) / 4.0)
        D["se_block"], D["se_tau1"] = np.array(se_block), np.array(tau1)
        La = defs.shift_coeffs(Lw, ky, defs.align_shift(phi1[m]))
        al = np.concatenate([La, defs.coeff_B(La, ky)[:, None, :]], axis=1)      # (nt, 5, nky): Phi Psi dBpar upar B
        lab = np.concatenate([Lw, defs.coeff_B(Lw, ky)[:, None, :]], axis=1)
        ny = int(cfg["ny"])
        D["y"] = np.arange(ny) * dims["Ly"] / ny
        for tag, X in (("al", al), ("lab", lab)):
            D[f"avg_{tag}"] = X.mean(axis=0)
            prof = np.stack([defs.profile(X[:, i], ky, ny, dims["Ly"])[1] for i in range(5)], axis=1)   # (nt, 5, ny)
            _, se, nb = stats.block_mean_se(tw, prof, se_block)
            D[f"se_{tag}"] = se
            _, sr, _ = stats.block_mean_se(tw, X.real, se_block)
            _, si, _ = stats.block_mean_se(tw, X.imag, se_block)
            D[f"sec_{tag}"] = sr + 1j * si
            D["se_nblocks"] = np.array(nb)
        blk, coh, bt = [], [], []
        for a, b in stats.block_edges(w0, w1, N_BLOCKS):
            mb = (tw >= a - 1e-9) & (tw <= b + 1e-9) if b >= w1 - 1e-9 else (tw >= a - 1e-9) & (tw < b - 1e-9)
            if mb.sum() < 2:
                blk.append(np.full(al.shape[1:], np.nan + 0j))
                coh.append([np.nan, np.nan])
            else:
                blk.append(al[mb].mean(axis=0))
                c2 = defs.coeff_B(Lw[mb], ky)[:, defs.kidx(ky, 2)]
                coh.append(list(defs.coherence_k2(c2, phi1[m][mb])))
            bt.append([a, b, int(mb.sum())])
        D["blk_al"], D["blk_coh"], D["blk_t"] = np.array(blk), np.array(coh), np.array(bt, float)
        c2 = defs.coeff_B(Lw, ky)[:, defs.kidx(ky, 2)]
        D["coh_window"] = np.array(defs.coherence_k2(c2, phi1[m]))
    D["window"] = np.array([w0, w1], float)
    files_read = [io.file_stat(p) for p in p0 + p1 + extra_files]
    meta = dict(run=run, run_id=cfg.get("run_id", os.path.basename(run)), kind=kind, cfg=cfg, window=[w0, w1],
                window_source=wsrc, t_sat=t_sat, inventory=inv, notes=notes, segments=[s["name"] for s in segs],
                files_read=files_read, dims=dims, cache="computed", defs_version=DEFS_VERSION)
    io.cache_save(cpath, key, dict(D, meta_json=np.array(json.dumps(meta, default=float))))
    D["meta"] = meta
    return D


# =============================================================================================== numbers
def _num(N, name, value, error=None, unit="", src="", window=None, **kw):
    d = dict(value=_f(value))
    if error is not None:
        d["error"] = _f(error)
    if window is not None:
        d["window"] = [float(window[0]), float(window[1])]
    if unit:
        d["unit"] = unit
    if src:
        d["source"] = src
    d.update(kw)
    N[name] = d


def _f(x):
    if isinstance(x, (list, tuple)):
        return [_f(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _f(x.tolist())
    if isinstance(x, (str, int, bool, dict)) or x is None:
        return x
    return str(x)


def numbers(D):
    """every scalar of A3-A7 (and the A1 identifiers) with window, error, unit and source; plus the arrays the figures
    need (returned separately as P)."""
    m = mods()
    camp, ts, zr = m["campaign"], m["ts"], m["zr"]
    meta = D["meta"]
    cfg, kind = meta["cfg"], meta["kind"]
    w0, w1 = meta["window"]
    W = (w0, w1)
    N, P = {}, {}
    t0, q, t1 = D["t0"], D["Q"], D["t1"]
    # ---------------- A3 window statistics on the 0.1 grid
    tg = stats.grid(w0, w1)
    P["tg"] = tg
    ok = len(tg) > 20
    if ok:
        qg = stats.on_grid(tg, t0, q)
        mq, eq, tau, neff = stats.mean_err(qg)
        _num(N, "Q_over_QMHD", mq, eq, "Q_MHD", "zr.mean_and_error on the 0.1 grid (outcome / assess)", W,
             tau_int=tau * ts.DT, n_eff=neff)
        for k, nm in (("sc_Q_es_over_QMHD", "Q_es_over_QMHD"), ("sc_Q_em_over_QMHD", "Q_em_over_QMHD")):
            if k in D:
                a, e, _, _ = stats.mean_err(stats.on_grid(tg, t0, D[k]))
                _num(N, nm, a, e, "Q_MHD", "zp_scalars, zr.mean_and_error, 0.1 grid", W)
        z, rdrift = zr.drift_z(qg)
        _num(N, "Q_drift_z", z, None, "", "zpinch_runtools.drift_z of Q/Q_MHD on the grid", W, drift_rel=_f(rdrift))
        Eg = stats.on_grid(tg, t0, D["E0"])
        _num(N, "E", Eg.mean(), stats.mean_err(Eg)[1], "box average", "energy diagnostic E", W)
        dg = stats.on_grid(tg, t1, D["dbx_max"])
        md, ed, _, _ = stats.mean_err(dg)
        _num(N, "dbx_max", md, ed, "", "<max_y dBx> (outcome dbx_max)", W)
        mg = -stats.on_grid(tg, t1, D["dbx_min"])
        _num(N, "dbx_negmin", *stats.mean_err(mg)[:2], "", "<-min_y dBx>", W)
        n = int(round(md))
        if decayed(meta):        # a dead run has no level: n none, never 0 (campaign.outcome)
            N["n"] = dict(value=None, window=list(W), source="none: outcome 'decayed' (campaign.outcome)")
            N["frac_near_n"] = dict(value=None, window=list(W), source="none: outcome 'decayed'")
        else:
            _num(N, "n", n, None, "", "round(<max_y dBx>) (campaign.outcome)", W)
            _num(N, "frac_near_n", float(np.mean(np.abs(dg - n) < camp.STREAMER_TOL)), None, "",
                 f"fraction of the 0.1 grid with |max_y dBx - n| < {camp.STREAMER_TOL} (campaign.outcome)", W)
        _num(N, "E_turb", *stats.mean_err(stats.on_grid(tg, t1, D["E_turb"]))[:2], "box average",
             "E - E_line (campaign.subcrit_series)", W)
        _num(N, "E_line", *stats.mean_err(stats.on_grid(tg, t1, D["E_line"]))[:2], "box average", "defs.e_line", W)
        _num(N, "E_xline", *stats.mean_err(stats.on_grid(tg, t1, D["E_xline"]))[:2], "box average", "defs.e_xline", W)
        for name, tag in (("B", "B"), ("upar", "upar")):
            for k in range(1, 5):
                a = 2 * np.abs(D["c_" + name][:, k - 1])
                _num(N, f"amp{k}_{tag}", *stats.mean_err(stats.on_grid(tg, t1, a))[:2], "",
                     f"2|c_{k}| of {tag} (real-space amplitude of the k_y = {k} harmonic)", W)
        r = D["c_upar"][:, 0] / np.where(np.abs(D["c_B"][:, 0]) > 0, D["c_B"][:, 0], np.nan)
        rabs = np.abs(r)
        okr = np.isfinite(rabs)
        _num(N, "ratio1_upar_B_abs", *stats.mean_err(stats.on_grid(tg, t1[okr], rabs[okr]))[:2], "",
             "|c_1(upar) / c_1(B)| (records interpolated to the 0.1 grid)", W)
        ph = np.angle(r[okr])
        cm = float(np.angle(np.mean(np.exp(1j * ph[(t1[okr] >= w0 - 1e-9) & (t1[okr] <= w1 + 1e-9)]))))
        phu = cm + np.angle(np.exp(1j * (ph - cm)))
        _num(N, "ratio1_upar_B_phase", *stats.mean_err(stats.on_grid(tg, t1[okr], phu))[:2], "rad",
             "arg(c_1(upar)/c_1(B)), wrapped about its circular window mean", W)
        P.update(qg=qg, dg=dg, mg=mg)
    else:
        N["warning"] = dict(value=f"window [{w0}, {w1}] holds {len(tg)} grid points: no A3 statistics")
    # outcome-style extras (both kinds; for subcrit they reproduce point.json outcome)
    t_end = float(t1[-1])
    _num(N, "dbx_end", D["dbx_max"][-1], None, "", "max_y dBx at the last 1d record (campaign.outcome)", None, t=t_end)
    wl = t1 >= max(min(camp.T_REF, t_end), t_end - camp.DECAYING_WIN) - 1e-9
    ws = (t1 >= w0 - 1e-9) & (t1 <= w1 + 1e-9)          # the statistics window [w0, w1] (= outcome window for subcrit)
    for tag, mm in (("stat", ws), ("last", wl)):
        sl, sg = camp.log_trend(t1[mm], D["dbx1sq"][mm])
        _num(N, f"streamer_trend_{tag}_slope", sl, sg, "1/(R/vA)",
             "campaign.log_trend of |dBx_ky1|^2 (outcome.streamer_trend)", [float(t1[mm][0]), float(t1[mm][-1])],
             mean=_f(float(D["dbx1sq"][mm].mean())))
    sl, sg = camp.log_trend(t1[wl], D["E_turb"][wl])
    _num(N, "trend500_slope", sl, sg, "1/(R/vA)", "campaign.log_trend of E_turb (outcome.trend500)",
         [float(t1[wl][0]), t_end])
    i50 = camp.e_turb_ref(t1, D["E_turb"])
    _num(N, "E_turb_ref", i50, None, "box average", "E_turb at t = T_REF = 50 (campaign.e_turb_ref)")
    # prod4: two-state (two_state.classify on the statistics grid, as assess / f_analyse)
    if ok and kind == "prod4":
        lab, eps = ts.classify(tg, qg, ts.QH, ts.QL)
        P["lab"] = lab
        th, tl = ts.DT * np.count_nonzero(lab == 1), ts.DT * np.count_nonzero(lab == -1)
        tot = ts.DT * np.count_nonzero(lab != 0)
        sw = sum(1 for x, y in zip(eps[:-1], eps[1:]) if x[0] != y[0])
        mean_in = lambda a, s: float(np.nanmean(a[lab == s])) if np.any(np.isfinite(a[lab == s])) else np.nan
        res = [("HL"[int(s < 0)] + (">" if (i == 0 or j == len(tg) - 1) else ""), float(tg[j] - tg[i] + ts.DT))
               for s, i, j in eps]
        fk = stats.on_grid(tg, t0, D["E_kx0"] / D["E0"]) if "E_kx0" in D else np.full(len(tg), np.nan)
        two = dict(f_high=th / tot if tot else np.nan, T_H=th, T_L=tl, f_cls=tot / (tg[-1] - tg[0] + ts.DT),
                   Q_H=mean_in(qg, 1), Q_L=mean_in(qg, -1), E_H=mean_in(Eg, 1), E_L=mean_in(Eg, -1),
                   kx0_H=mean_in(fk, 1), kx0_L=mean_in(fk, -1), switches=sw)
        for k, v in two.items():
            _num(N, "two_state_" + k, v, None, "", "two_state.classify / two_state.stats on the statistics grid", W)
        N["two_state_residences"] = dict(value=[f"{a}{b:.0f}" for a, b in res], window=list(W))
        # consistency with two_state.stats' own line (printed precision)
        line = ts.stats(meta["run_id"], tg, qg, Eg, lab, eps, fk).split()
        N["two_state_stats_line"] = dict(value=" ".join(line))
    # ---------------- A4 histograms
    if ok:
        for nm, x in (("dbx_max", dg), ("dbx_negmin", mg)):
            fr = stats.near_integer_fractions(x, camp.STREAMER_TOL)
            N[f"A4_frac_near_int_{nm}"] = dict(value={str(k): v for k, v in fr.items()}, window=list(W),
                                               source=f"fraction of the 0.1 grid within +-{camp.STREAMER_TOL} of n")
    # ---------------- A5 phase
    mw = (t1 >= w0 - 1e-9) & (t1 <= w1 + 1e-9)
    tw, pw = t1[mw], D["phi1"][mw]
    if mw.sum() > 20:
        dtr = float(np.median(np.diff(tw)))
        sl, sg = stats.drift(tw, pw)
        _num(N, "phase_drift", sl, sg, "rad/(R/vA)", "mean of the record increments of phi_1 / dt, error "
             "zr.mean_and_error of the increments (stationary for a drifting random walk)", W)
        pd = pw - sl * (tw - tw[0])
        lags = np.unique(np.round(np.geomspace(1, max(2, min(len(tw) // 4, 500)), 40)).astype(int))
        P["msd_lag"] = lags * dtr
        P["msd_raw"] = stats.msd(tw, pw, lags)
        P["msd_det"] = stats.msd(tw, pd, lags)
        fm = (P["msd_lag"] >= MSD_FIT[0] - 1e-9) & (P["msd_lag"] <= MSD_FIT[1] + 1e-9) & (P["msd_det"] > 0)
        if fm.sum() >= 3:
            Dif = float(np.sum(P["msd_lag"][fm] * P["msd_det"][fm]) / np.sum(P["msd_lag"][fm] ** 2) / 2.0)
            alpha = float(np.polyfit(np.log(P["msd_lag"][fm]), np.log(P["msd_det"][fm]), 1)[0])
        else:
            Dif = alpha = np.nan
        _num(N, "phase_diffusivity", Dif, None, "rad^2/(R/vA)",
             f"MSD(detrended phi_1) = 2 D lag, least squares through 0 over lags {MSD_FIT} R/vA", W,
             msd_exponent=_f(alpha), note="linear (diffusive) if msd_exponent ~ 1")
        for lag in PHASE_LAGS:
            inc = stats.increments(tw, pw, lag)
            P[f"inc{lag:g}"] = inc
            _num(N, f"phase_inc_rms_{lag:g}", float(np.sqrt(np.mean(inc ** 2))) if inc.size else np.nan, None, "rad",
                 f"rms of phi_1(t + {lag:g}) - phi_1(t), overlapping", W)
        gw = stats.grid_windows(tw, pw, KYENV_WIN)
        P["kyenv_windows"] = np.array(gw) if gw else np.zeros((0, 4))
        if gw:
            g = np.array(gw)
            _num(N, "phase_frac_jump25", float(np.mean(np.abs(g[:, 2]) > PHASE_JUMP)), None, "",
                 f"fraction of the {len(gw)} kyenv windows [25j, 25(j+1)] with |end - start phi_1| > {PHASE_JUMP} rad", W)
            _num(N, "phase_frac_spread25", float(np.mean(g[:, 3] > PHASE_JUMP)), None, "",
                 f"fraction of the kyenv windows with max - min of phi_1 > {PHASE_JUMP} rad", W)
        _num(N, "phase_slip_risk", defs.phase_slip_risk(D["c_B"][mw, 0]), None, "records",
             "records in the window with |c_1(B)| < 0.1 median (phase ill-defined)", W)
    # ---------------- A6 profiles
    if "avg_al" in D:
        ky, ny, Ly = D["ky"], len(D["y"]), meta["dims"]["Ly"]
        cB = D["avg_al"][4]
        yf = np.arange(N_FINE) * Ly / N_FINE
        _, pf = defs.profile(cB, ky, N_FINE, Ly)
        _, dpf = defs.profile(cB, ky, N_FINE, Ly, deriv=1)
        P.update(yf=yf, pf=pf, dpf=dpf)
        for tag, idx in (("B", 4), ("upar", 3)):
            a, b = defs.sin_cos(D["avg_al"][idx], ky, KMAX_A6)
            ea, eb = defs.sin_cos(D["sec_al"][idx], ky, KMAX_A6)       # se of 2 Re / -2 Im parts
            N[f"A6_coeffs_{tag}"] = dict(a=_f(list(a)), b=_f(list(b)), a_se=_f(list(np.abs(ea))), b_se=_f(list(np.abs(eb))),
                                         k=list(range(1, KMAX_A6 + 1)), window=list(W),
                                         source="streamer-frame average; <.>(y) = sum a_k cos ky + b_k sin ky; se from "
                                                f"{float(D['se_block']):.0f}-R/vA blocks (max({SE_BLOCK:g}, 2 tau_int "
                                                "|c_1(B)|^2))", n_blocks=_f(D["se_nblocks"]),
                                         few_blocks=bool(int(D["se_nblocks"]) < SE_MIN_BLOCKS))
        R, rr = defs.half_period_residual(pf)
        P["resid"] = R
        _num(N, "A6_residual_rms_ratio", rr, None, "", "rms(<B>(y) + <B>(y + Ly/2)) / rms(<B>), streamer frame", W)
        _num(N, "A6_even_share", defs.even_share(cB, ky), None, "", "sum_{k even}|c_k|^2 / sum_k |c_k|^2 of <B>", W)
        _num(N, "A6_even_share_lab", defs.even_share(D["avg_lab"][4], ky), None, "", "same, lab-frame <B>", W)
        ter = defs.terraces(yf, pf, dpf)
        zc = defs.zero_crossings(yf, pf, dpf)
        N["A6_terraces"] = dict(value=ter, n=len(ter), window=list(W),
                                source="|d_y<B>| < 10 % max|d_y<B>|, streamer frame, periodic")
        N["A6_zero_crossings"] = dict(value=zc, window=list(W))
        _num(N, "A6_n_terraces", len(ter), None, "", "number of terraces", W)
        blocks = []
        for j, (a, b, nrec) in enumerate(D["blk_t"]):
            c = D["blk_al"][j][4]
            if not np.all(np.isfinite(c)):
                continue
            _, pb = defs.profile(c, ky, N_FINE, Ly)
            _, dpb = defs.profile(c, ky, N_FINE, Ly, deriv=1)
            ak, bk = defs.sin_cos(c, ky, KMAX_A6)
            blocks.append(dict(t=[float(a), float(b)], records=int(nrec), residual_rms_ratio=_f(defs.half_period_residual(pb)[1]),
                               even_share=_f(defs.even_share(c, ky)), amp=_f(list(np.hypot(ak, bk))),
                               n_terraces=len(defs.terraces(yf, pb, dpb)),
                               coherence_k2_streamer=_f(D["blk_coh"][j][0]), coherence_k2_lab=_f(D["blk_coh"][j][1])))
        N["A6_blocks"] = dict(value=blocks, source=f"{N_BLOCKS} equal blocks of the window; amp = sqrt(a_k^2+b_k^2), k=1..8")
        _num(N, "A6_coherence_k2_streamer", D["coh_window"][0], None, "", "|<c2 e^{-2i phi1}>|^2/<|c2|^2>, whole window", W)
        _num(N, "A6_coherence_k2_lab", D["coh_window"][1], None, "", "|<c2>|^2/<|c2|^2>, whole window", W)
        N["A6_se_block"] = dict(value=_f(float(D["se_block"])), n_blocks=_f(D["se_nblocks"]), unit="R/vA",
                                tau_int_c1=_f(float(D["se_tau1"])), few_blocks=bool(int(D["se_nblocks"]) < SE_MIN_BLOCKS),
                                source=f"max({SE_BLOCK:g}, 2 tau_int(|c_1(B)|^2) over the window; A7 estimator); "
                                       "a quarter of the window if tau_int is undefined; flag few_blocks: < "
                                       f"{SE_MIN_BLOCKS} blocks")
    # ---------------- A7 memory times
    if mw.sum() > 20:
        dtr = float(np.median(np.diff(tw)))
        P["acf"] = {}
        for k in range(1, 5):
            x = np.abs(D["c_B"][mw, k - 1]) ** 2
            te, ti, tz = stats.memory_times(x, dtr)
            P["acf"][k] = stats.acf(x)
            _num(N, f"A7_tau_e_k{k}", te, None, "R/vA", f"1/e time of the ACF of |c_{k}(B)|^2", W)
            _num(N, f"A7_tau_int_k{k}", ti, None, "R/vA", f"int_0^T* rho, T* = first zero ({_f(tz)})", W,
                 T_star=_f(tz), short_window=bool(np.isfinite(ti) and (w1 - w0) < 20 * ti))
    # ---------------- A8 stationarity (subcritical rules, stationarity.assess_subcrit; prod4: its own assess rules)
    a8(D, N, P)
    return N, P


def a8(D, N, P):
    """A8: stationarity.assess_subcrit on the run's whole data (the window the subcritical rules would choose and the
    settled / not-settled verdict with its tests), plus the quarter means of Q and max_y dBx over the Stage A
    statistics window. The rules are the ones frozen into the run (point.json subcrit.params, named subcrit.rules), as
    campaign.py assess uses them; a run without them: the module's defaults (rules_source says which).
    prod4: not applicable (their own assess rules)."""
    meta = D["meta"]
    if meta["kind"] != "subcrit":
        N["A8"] = dict(value="n/a (prod4: assess rules)")
        return
    st = mods()["st"]
    sr = dict(t0d=D["t0"], q=D["Q"], t=D["t1"], dbx=D["dbx_max"], dbx1sq=D["dbx1sq"], c3abs=np.abs(D["c_B"][:, 2]))
    sub = meta["cfg"].get("subcrit") or {}
    tsm = float(sub.get("t_stat_min", 0.0))
    if sub.get("params"):
        r = st.assess_subcrit(sr, tsm, sub["params"], sub.get("rules", "unnamed rules"))
        src = "frozen in the run (point.json subcrit.params)"
    else:
        r = st.assess_subcrit(sr, tsm)
        src = "current defaults of stationarity.py (no subcrit.params in point.json)"
    w0, w1 = meta["window"]
    N["A8"] = dict(st.jsonable(r), verdict=st.why(r), t_stat_min=tsm, rules_source=src,
                   quarters_stat_window=st.jsonable(dict(window=[w0, w1], Q=st.quarter_means(sr["t0d"], sr["q"], w0, w1),
                                                         dbx=st.quarter_means(sr["t"], sr["dbx"], w0, w1))),
                   source="stationarity.assess_subcrit (runs/tools/stationarity.py) on all the run's records")
    if decayed(meta):      # the tests stay for the record; a dead run is neither settled nor not settled
        td = (meta["cfg"]["outcome"] or {}).get("t_decay")
        N["A8"].update(settled=None, verdict=f"n/a: decayed at t = {td:g}" if td is not None else "n/a: decayed",
                       tests_verdict=st.why(r))
    P["a8_window"] = r["window"]


def decayed(meta):
    """the run's outcome is "decayed" (point.json; subcritical runs only)."""
    return meta["kind"] == "subcrit" and (meta["cfg"].get("outcome") or {}).get("verdict") == "decayed"


# =============================================================================================== outputs
def stamp(meta, opts):
    git = sorted({r.get("flucs_git") or "?" for r in meta["inventory"]})
    w = meta["window"]
    return (f"{meta['run_id']}  window [{w[0]:g}, {w[1]:g}]  flucs {','.join(git)}  analysis {opts['analysis_git']}  "
            f"{opts['date']}")


def write(run, D, N, P, opts):
    meta = D["meta"]
    out = opts["outdir"]
    for d in ("figs", "data"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    st = stamp(meta, opts)
    meta["A1_decay_checks"] = a1(meta)["decay_checks"]
    a8n = N.get("A8") or {}
    meta.update(a8_verdict=a8n.get("verdict", a8n.get("value")), a8_window=a8n.get("window"),
                a8_rules=a8n.get("rules_version"), a8_rules_source=a8n.get("rules_source"), a8_rule_values=a8n.get("rules"))
    fl = figs.run_figures(D, N, P, meta, os.path.join(out, "figs"), st, opts.get("pdf", False))
    # data/: tables not in a figure CSV
    if "A6_terraces" in N:
        with open(os.path.join(out, "data", "A6_terraces.csv"), "w") as fh:
            fh.write("# streamer-frame <B> terraces (|d_y<B>| < 10% max); zero crossings below\ny_centre,width,value,vmin,vmax\n")
            for r in N["A6_terraces"]["value"]:
                fh.write(f"{r['y_centre']:.6g},{r['width']:.6g},{r['value']:.6g},{r['vmin']:.6g},{r['vmax']:.6g}\n")
            fh.write("# zero crossings: y,slope\n")
            for r in N["A6_zero_crossings"]["value"]:
                fh.write(f"# {r['y']:.6g},{r['slope']:.6g}\n")
        with open(os.path.join(out, "data", "A6_blocks.csv"), "w") as fh:
            fh.write("t0,t1,records,residual_rms_ratio,even_share,n_terraces,coh_k2_streamer,coh_k2_lab,"
                     + ",".join(f"amp{k}" for k in range(1, KMAX_A6 + 1)) + "\n")
            for b in N["A6_blocks"]["value"]:
                fh.write(",".join(str(x) for x in [*b["t"], b["records"], b["residual_rms_ratio"], b["even_share"],
                                                     b["n_terraces"], b["coherence_k2_streamer"], b["coherence_k2_lab"],
                                                     *b["amp"]]) + "\n")
    inv = meta["inventory"]
    with open(os.path.join(out, "data", "A1_inventory.csv"), "w") as fh:
        fh.write("segment,seg_ok,running,flucs_git,n0d,dup0d,t0d_first,t0d_last,n1d,dup1d,t1d_first,t1d_last,files,missing\n")
        for r in inv:
            a, b = r.get("0d", {}), r.get("1d", {})
            fh.write(",".join(str(x) for x in [r["name"], r["seg_ok"], r["running"], r["flucs_git"], a.get("n"), a.get("dup"),
                                                 a.get("t_first"), a.get("t_last"), b.get("n"), b.get("dup"), b.get("t_first"),
                                                 b.get("t_last"), " ".join(sorted(r["files"])), " ".join(r["missing"])]) + "\n")
    allnum = dict(run_id=meta["run_id"], kind=meta["kind"], window=meta["window"], window_source=meta["window_source"],
                  t_sat=_f(meta["t_sat"]), defs_version=DEFS_VERSION, A1=a1(meta), numbers=N)
    tmp = os.path.join(out, "numbers.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(allnum, fh, indent=1, default=_f)
    os.replace(tmp, os.path.join(out, "numbers.json"))
    with open(os.path.join(out, "README.txt"), "w") as fh:
        fh.write(readme(meta, opts, fl))
    return fl


def a1(meta):
    """A1 identifiers and provenance."""
    cfg = meta["cfg"]
    inv = meta["inventory"]
    d = dict(run_id=meta["run_id"], kind=meta["kind"], kP=cfg.get("kP"), kb=cfg.get("kb"), tier=cfg.get("tier"),
             grid=[cfg.get("nx"), cfg.get("ny"), cfg.get("nz")], nu_perp=cfg.get("nu_perp"), nu_z=cfg.get("nu_z"),
             cadence=cfg.get("cadence"), segments=len(inv),
             t_range_0d=[inv[0].get("0d", {}).get("t_first"), inv[-1].get("0d", {}).get("t_last")],
             t_range_1d=[inv[0].get("1d", {}).get("t_first"), inv[-1].get("1d", {}).get("t_last")],
             notes=meta["notes"], flucs_git=sorted({r.get("flucs_git") or "?" for r in inv}),
             has_kyenv=[r["name"] for r in inv if "kyenv" in r["files"]])
    if meta["kind"] == "subcrit":
        ic = cfg.get("ic") or {}
        d.update(ic_type=ic.get("type"), kick_energy=(ic.get("kick") or {}).get("energy"),
                 kick_energy_over_e_ref=(ic.get("kick") or {}).get("energy_over_e_ref"),
                 streamer_amp=(ic.get("kick") or {}).get("streamer_amp"),
                 donor=(ic.get("donor") or {}).get("run_id"), donor_t_state=(ic.get("donor") or {}).get("t_state"),
                 line=cfg.get("line"), outcome=cfg.get("outcome"))
    checks, verdicts = io.assess_log(meta["run"])
    d["assess_last"] = verdicts[-1] if verdicts else None
    d["decay_checks"] = [[t, v] for t, v, _ in checks]
    return d


def readme(meta, opts, figlist):
    pc = opts["prov"]
    L = [f"zp_analysis Stage A -- {meta['run_id']} ({meta['kind']})",
         f"command: {opts['command']}", f"date: {opts['date']}",
         f"analysis git: {pc['analysis_git']}  (zpinch_tools/analysis)", f"flucs src git (readers): {pc['flucs_src_git']}",
         "flucs git of the run (flucs_git.txt): " + ", ".join(sorted({r.get('flucs_git') or '?' for r in meta['inventory']})),
         f"definitions version: {DEFS_VERSION}",
         f"window: [{meta['window'][0]:g}, {meta['window'][1]:g}]  ({meta['window_source']})"
         + (f"  t_sat {meta['t_sat']:.2f}" if meta.get('t_sat') is not None and np.isfinite(meta['t_sat']) else ""),
         f"cache: {meta.get('cache')}",
         f"A8 stationarity (subcritical rules {meta.get('a8_rules') or 'n/a'}): {meta.get('a8_verdict', 'n/a')}"
         + (f"  window [{meta['a8_window'][0]:g}, {meta['a8_window'][1]:g}]" if meta.get("a8_window") else ""),
         *([f"A8 rules: {meta['a8_rules_source']}: " + ", ".join(f"{k} {v:g}" if v is not None else f"{k} off"
                                                                for k, v in meta["a8_rule_values"].items())]
           if meta.get("a8_rule_values") else []),
         "imported code: " + "; ".join(f"{k} {pc[k + '_file']} md5 {pc[k + '_md5']}" for k in ("campaign", "fa", "ts", "zr", "st")),
         f"campaign.py repo copy md5 {pc['campaign_repo_md5']} ({'same' if pc['campaign_repo_md5'] == pc['campaign_md5'] else 'DIFFERS'})",
         f"readers {pc['readers_file']} md5 {pc['readers_md5']}",
         "notes:"] + [f"  {n}" for n in meta["notes"] or ["(none)"]] + ["figures:"] + [f"  {f}" for f in figlist] + \
        ["files read (path size mtime):"] + [f"  {f['path']} {f['size']} {f['mtime']:.0f}" for f in meta["files_read"]]
    return "\n".join(L) + "\n"


def analyse_run(run, opts):
    """compute (cached) + numbers + outputs for one run; returns (run_id, numbers dict, figure list)."""
    D = compute(run, opts)
    N, P = numbers(D)
    fl = write(run, D, N, P, opts)
    return D["meta"]["run_id"], N, fl
