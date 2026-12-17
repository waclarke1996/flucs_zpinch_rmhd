"""
Plotting only: every figure is drawn from arrays computed in defs / stats / stage_a (no figure computes a physics
quantity), carries a footer stamp (run id, window, flucs git, analysis git, date) and is saved as <name>.png
(150 dpi; --pdf adds <name>.pdf) with the plotted arrays in <name>.csv (columns of unequal length padded blank).
Colours: fixed categorical order (blue, orange, aqua, yellow, magenta, green, violet, red); one y-scale per panel.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, WIN = "#666666", "#191919", "#efefef"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.0, "legend.frameon": False, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})


def _cell(x):
    if isinstance(x, (float, np.floating)):
        return f"{x:.7g}" if np.isfinite(x) else ""
    if isinstance(x, (int, np.integer, bool, np.bool_)):
        return str(int(x))
    if isinstance(x, (complex, np.complexfloating)):
        return f"{x:.7g}"
    return "" if x is None else str(x).replace(",", ";")


def save_csv(path, cols):
    """cols: dict name -> 1D array (any lengths): one column each, blank-padded."""
    names = list(cols)
    arrs = [np.atleast_1d(np.asarray(cols[k], dtype=object if isinstance(cols[k], list) else None)) for k in names]
    n = max((len(a) for a in arrs), default=0)
    with open(path, "w") as fh:
        fh.write(",".join(names) + "\n")
        for i in range(n):
            fh.write(",".join(_cell(a[i]) if i < len(a) else "" for a in arrs) + "\n")


def finish(fig, outdir, name, stamp, cols, pdf=False):
    fig.text(0.01, 0.005, stamp, fontsize=6, color=GREY, ha="left", va="bottom")
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=150)
    if pdf:
        fig.savefig(os.path.join(outdir, name + ".pdf"))
    plt.close(fig)
    save_csv(os.path.join(outdir, name + ".csv"), cols)
    return name + ".png"


def shade(ax, w, label=True):
    ax.axvspan(w[0], w[1], color=WIN, zorder=0, label="statistics window" if label else None)


def shade_a8(ax, w, label=True):
    """the window the subcritical stationarity rules (A8) would choose: a band along the top of the panel + its start."""
    if not w:
        return
    ax.axvspan(w[0], w[1], ymin=0.96, ymax=1.0, color=C[5], alpha=0.8, lw=0, zorder=3,
               label="A8 window (stationarity rules)" if label else None)
    ax.axvline(w[0], color=C[5], lw=0.8, ls="--", zorder=3)


def plot_q_log(ax, t, q, **kw):
    """Q/Q_MHD against time on a log axis (Will 2026-12-14): non-positive values masked, their count in the label."""
    q = np.asarray(q, float)
    bad = ~(q > 0)
    lab = kw.pop("label", "Q/Q_MHD")
    nb = int(np.count_nonzero(bad & np.isfinite(q)))
    ax.plot(t, np.where(bad, np.nan, q), label=lab + (f" ({nb} values <= 0 masked)" if nb else ""), **kw)
    ax.set_yscale("log")
    return nb


def _logy_if_wide(ax, y):
    y = np.asarray(y)
    y = y[np.isfinite(y) & (y > 0)]
    if y.size and np.max(y) / max(np.median(y), 1e-300) > 50:
        ax.set_yscale("log")


# ============================================================================================== per run
def run_figures(D, N, P, meta, out, stamp, pdf=False):
    w = meta["window"]
    fl = []
    t0, t1 = D["t0"], D["t1"]
    # ---------------- A2: 0d histories
    fig, ax = plt.subplots(4, 1, figsize=(8, 8.5), sharex=True)
    shade(ax[0], w)
    shade_a8(ax[0], P.get("a8_window"))
    plot_q_log(ax[0], t0, D["Q"], color=C[0], lw=0.6)
    if "lab" in P:
        ax[0].fill_between(P["tg"], 0, 1, where=P["lab"] == 1, color=C[1], alpha=0.25,
                           transform=ax[0].get_xaxis_transform(), label="two-state high", lw=0)
        ax[0].fill_between(P["tg"], 0, 1, where=P["lab"] == -1, color=C[2], alpha=0.20,
                           transform=ax[0].get_xaxis_transform(), label="two-state low", lw=0)
    ax[0].set_ylabel("Q/Q_MHD")
    ax[0].legend(loc="upper right", ncol=3)
    ax[1].plot(t0, D["E0"], color=C[0], label="E")
    if "E_kx0" in D:
        ax[1].plot(t0, D["E_kx0"], color=C[1], label="E(k_x = 0)")
    _logy_if_wide(ax[1], D["E0"])
    ax[1].set_ylabel("energy (box avg)")
    ax[1].legend(loc="upper right")
    ax[2].semilogy(t0, D["dt"], color=C[0], label="dt (last step)")
    if "sc_dt_min" in D:
        ax[2].semilogy(t0, D["sc_dt_min"], color=C[1], label="dt_min since previous record")
    ax[2].set_ylabel("time step")
    ax[2].legend(loc="lower right")
    for i, k in enumerate(("sc_E_ky0kz0_frac", "sc_E_kx0_frac")):
        if k in D:
            ax[3].plot(t0, D[k], color=C[i], label=k[3:])
    ax[3].set_ylabel("energy fraction")
    ax[3].set_xlabel("t [R/v_A]")
    ax[3].legend(loc="upper right")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    cols = dict(t=t0, Q_over_QMHD=D["Q"], E=D["E0"], dt=D["dt"])
    for k in ("E_kx0", "sc_dt_min", "sc_E_ky0kz0_frac", "sc_E_kx0_frac"):
        if k in D:
            cols[k] = D[k]
    if "lab" in P:
        cols.update(t_grid=P["tg"], two_state_label=P["lab"])
    if P.get("a8_window"):
        cols["a8_window"] = list(P["a8_window"])
    fl.append(finish(fig, out, "A2_history_0d", stamp, cols, pdf))

    # ---------------- A2: 1d histories
    fig, ax = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    shade(ax[0], w)
    shade_a8(ax[0], P.get("a8_window"))
    ax[0].plot(t1, D["dbx_max"], color=C[0], label="max_y dB_x")
    ax[0].plot(t1, -D["dbx_min"], color=C[1], label="-min_y dB_x")
    top = np.nanmax([np.nanmax(D["dbx_max"]), np.nanmax(-D["dbx_min"]), 1.0])
    for n in range(0, int(np.ceil(top)) + 1):
        ax[0].axhline(n, color=GREY, lw=0.4, ls=":")
    ax[0].set_ylabel("plateau level")
    ax[0].legend(loc="upper right", ncol=3)
    for i, (k, nm) in enumerate((("E_at", "E"), ("E_line", "E_line (y-line)"), ("E_turb", "E_turb = E - E_line"),
                                 ("E_xline", "E_xline (k_y = k_z = 0)"))):
        ax[1].plot(t1, np.maximum(D[k], 1e-300), color=C[i], label=nm)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("energy (box avg)")
    ax[1].legend(loc="lower right", ncol=2)
    ref = N.get("E_turb_ref", {}).get("value")
    if ref:
        ax[2].semilogy(t1, np.maximum(D["E_turb"] / ref, 1e-300), color=C[0], label="E_turb / E_turb(t = 50)")
        ax[2].legend(loc="lower right")
    dc = list(meta.get("A1_decay_checks") or [])
    for tc, v in dc:
        ax[2].axvline(tc, color=C[3] if v == "none" else C[7], lw=0.5, ls="--")
    ax[2].set_ylabel("E_turb / E_turb(50)")
    ax[2].set_xlabel("t [R/v_A]" + ("   (dashed: decay checks, assess.log)" if dc else ""))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    cols = dict(t=t1, dbx_max=D["dbx_max"], dbx_negmin=-D["dbx_min"], E=D["E_at"], E_line=D["E_line"],
                E_turb=D["E_turb"], E_xline=D["E_xline"])
    if ref:
        cols["E_turb_over_ref"] = D["E_turb"] / ref
    if dc:
        cols.update(check_t=[x[0] for x in dc], check_verdict=np.array([x[1] for x in dc], dtype=object))
    if P.get("a8_window"):
        cols["a8_window"] = list(P["a8_window"])
    fl.append(finish(fig, out, "A2_history_1d", stamp, cols, pdf))

    # ---------------- A2: harmonics, phase, upar/B ratio
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    cols = dict(t=t1)
    for j, (nm, lab_) in enumerate((("B", "dB_x"), ("upar", "u_par"))):
        shade(ax[j], w, j == 0)
        for k in range(1, 5):
            a = 2 * np.abs(D["c_" + nm][:, k - 1])
            ax[j].plot(t1, a, color=C[k - 1], lw=0.7, label=f"k_y = {k}")
            cols[f"amp{k}_{nm}"] = a
        ax[j].set_ylabel(f"2|c_k| of {lab_}")
        ax[j].legend(loc="upper right", ncol=4)
    ax[2].plot(t1, D["phi1"], color=C[0], lw=0.7)
    ax[2].set_ylabel("phi_1 = arg c_1(dB_x) [rad]")
    cols["phi1"] = D["phi1"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = D["c_upar"][:, 0] / D["c_B"][:, 0]
    ax[3].plot(t1, np.abs(r), color=C[0], lw=0.7, label="|c_1(u_par)/c_1(dB_x)|")
    ax[3].plot(t1, np.angle(r), color=C[1], lw=0.5, label="arg c_1(u_par)/c_1(dB_x) [rad]")
    ax[3].legend(loc="upper right")
    ax[3].set_xlabel("t [R/v_A]")
    cols.update(ratio_abs=np.abs(r), ratio_phase=np.angle(r))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fl.append(finish(fig, out, "A2_harmonics_phase", stamp, cols, pdf))

    # ---------------- A4 histograms
    if "dg" in P:
        dg, mg = P["dg"], P["mg"]
        hi = np.ceil(max(np.nanmax(dg), np.nanmax(mg), 1.0)) + 0.5
        edges = np.arange(0.0, hi + 1e-9, 0.05)
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
        cols = dict(edges=edges)
        for j, (x, nm, key) in enumerate(((dg, "max_y dB_x", "dbx_max"), (mg, "-min_y dB_x", "dbx_negmin"))):
            h, _ = np.histogram(x, edges, density=True)
            ax[j].stairs(h, edges, color=C[j], fill=True, alpha=0.8)
            for n in range(0, int(hi) + 1):
                ax[j].axvline(n, color=GREY, lw=0.5, ls=":")
            fr = N.get(f"A4_frac_near_int_{key}", {}).get("value", {})
            txt = "  ".join(f"{k}:{v:.2f}" for k, v in fr.items() if v > 0.005)
            ax[j].set_title(f"{nm}; fraction within 0.25 of n: {txt}", fontsize=7)
            ax[j].set_xlabel(nm)
            ax[j].set_ylabel("pdf (0.1 grid)")
            cols[f"pdf_{key}"] = h
        H, xe, ye = np.histogram2d(dg, mg, [edges, edges], density=True)
        from matplotlib.colors import LinearSegmentedColormap
        cm = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
        ax[2].pcolormesh(xe, ye, H.T, cmap=cm, shading="flat")
        ax[2].plot([0, hi], [0, hi], color=GREY, lw=0.5, ls="--")
        ax[2].set_xlabel("max_y dB_x")
        ax[2].set_ylabel("-min_y dB_x")
        ax[2].set_title("joint pdf (dashed: equal levels)", fontsize=7)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        cols["hist2d_rowmajor_x_by_y"] = H.ravel()
        fl.append(finish(fig, out, "A4_histograms", stamp, cols, pdf))

    # ---------------- A5 phase
    if "msd_lag" in P:
        m = (t1 >= w[0] - 1e-9) & (t1 <= w[1] + 1e-9)
        fig, ax = plt.subplots(2, 2, figsize=(10, 6.5))
        sl = N["phase_drift"]["value"] or 0.0
        ax[0, 0].plot(t1[m], D["phi1"][m], color=C[0], lw=0.7, label="phi_1")
        ax[0, 0].plot(t1[m], D["phi1"][m][0] + sl * (t1[m] - t1[m][0]), color=C[1], lw=1,
                      label=f"drift {sl:.3g} rad/(R/v_A)")
        ax[0, 0].set_xlabel("t [R/v_A]")
        ax[0, 0].set_ylabel("phi_1 [rad]")
        ax[0, 0].legend(loc="best")
        ax[0, 1].loglog(P["msd_lag"], P["msd_raw"], "o-", color=C[0], ms=3, label="MSD phi_1")
        ax[0, 1].loglog(P["msd_lag"], P["msd_det"], "s-", color=C[1], ms=3, label="MSD, drift removed")
        Dif = N["phase_diffusivity"]["value"]
        if Dif:
            ax[0, 1].loglog(P["msd_lag"], 2 * Dif * P["msd_lag"], color=GREY, lw=0.8, ls="--",
                            label=f"2 D lag, D = {Dif:.3g} (exp. {N['phase_diffusivity']['msd_exponent']:.2f})")
        ax[0, 1].set_xlabel("lag [R/v_A]")
        ax[0, 1].set_ylabel("rad^2")
        ax[0, 1].legend(loc="best")
        cols = dict(t=t1[m], phi1=D["phi1"][m], lag=P["msd_lag"], msd=P["msd_raw"], msd_detrended=P["msd_det"])
        for j, lag in enumerate((5.0, 25.0)):
            inc = P.get(f"inc{lag:g}", np.zeros(0))
            if inc.size:
                e = np.linspace(-np.pi, np.pi, 61) * max(1.0, np.ceil(np.max(np.abs(inc)) / np.pi))
                h, _ = np.histogram(inc, e, density=True)
                ax[1, j].stairs(h, e, color=C[j], fill=True, alpha=0.8)
                cols[f"edges_inc{lag:g}"] = e
                cols[f"pdf_inc{lag:g}"] = h
            for s in (-0.3, 0.3):
                ax[1, j].axvline(s, color=GREY, lw=0.5, ls=":")
            ax[1, j].set_xlabel(f"phi_1(t + {lag:g}) - phi_1(t) [rad]")
            ax[1, j].set_ylabel("pdf")
            fj = N.get("phase_frac_jump25", {}).get("value")
            ax[1, j].set_title(f"rms {N[f'phase_inc_rms_{lag:g}']['value']:.3g} rad" +
                               (f"; kyenv windows with |dphi| > 0.3: {fj:.2f}" if lag == 25.0 and fj is not None else ""),
                               fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fl.append(finish(fig, out, "A5_streamer_phase", stamp, cols, pdf))

    # ---------------- A6 profiles
    if "avg_al" in D:
        y = D["y"]
        Ly = meta["dims"]["Ly"]
        from .defs import profile
        ky = D["ky"]
        fig, ax = plt.subplots(2, 3, figsize=(12, 6.8))
        names = (("B", 4, "dB_x = -d_y Psibar"), ("upar", 3, "u_par bar"), ("Phi", 0, "Phi bar"),
                 ("Psi", 1, "Psi bar"), ("dBpar", 2, "dB_par bar"))
        cols = dict(y=y)
        for j, (nm, i, lab_) in enumerate(names):
            a = ax.flat[j]
            pa = profile(D["avg_al"][i], ky, len(y), Ly)[1]
            pl = profile(D["avg_lab"][i], ky, len(y), Ly)[1]
            a.fill_between(y, pa - D["se_al"][i], pa + D["se_al"][i], color=C[0], alpha=0.25, lw=0)
            a.plot(y, pa, color=C[0], label="streamer frame")
            a.plot(y, pl, color=C[1], lw=0.8, label="lab frame")
            a.set_xlabel("y")
            a.set_title(lab_, fontsize=8)
            cols.update({f"{nm}_streamer": pa, f"{nm}_streamer_se": D["se_al"][i], f"{nm}_lab": pl,
                         f"{nm}_lab_se": D["se_lab"][i]})
            if nm == "B":
                a.legend(loc="best")
                for r in N.get("A6_terraces", {}).get("value", []):
                    y0 = r["y_centre"] - r["width"] / 2
                    a.axvspan(y0, y0 + r["width"], color=C[3], alpha=0.2, lw=0)
                    if y0 < 0:
                        a.axvspan(y0 + Ly, Ly, color=C[3], alpha=0.2, lw=0)
                    if y0 + r["width"] > Ly:
                        a.axvspan(0, y0 + r["width"] - Ly, color=C[3], alpha=0.2, lw=0)
                for n in range(-int(np.ceil(np.max(np.abs(pa)))), int(np.ceil(np.max(np.abs(pa)))) + 1):
                    a.axhline(n, color=GREY, lw=0.4, ls=":")
        a = ax.flat[5]
        a.plot(P["yf"], P["pf"], color=C[0], label="<dB_x> streamer frame")
        a.plot(P["yf"], P["resid"], color=C[7], label="R(y) = <dB_x>(y) + <dB_x>(y + L_y/2)")
        a.set_xlabel("y")
        a.set_title(f"half-period residual: rms ratio {N['A6_residual_rms_ratio']['value']:.3g}; even share "
                    f"{N['A6_even_share']['value']:.3g}", fontsize=7)
        a.legend(loc="best")
        cols.update(y_fine=P["yf"], B_streamer_fine=P["pf"], dB_dy_fine=P["dpf"], residual=P["resid"])
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fl.append(finish(fig, out, "A6_profiles", stamp, cols, pdf))

        # blocks
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
        cols = dict(y=P["yf"])
        bl = N["A6_blocks"]["value"]
        for j, b in enumerate(bl):
            c = D["blk_al"][j][4]
            pb = profile(c, ky, len(P["yf"]), Ly)[1]
            ax[0].plot(P["yf"], pb, color=C[j % 8], label=f"{b['t'][0]:.0f}-{b['t'][1]:.0f}")
            cols[f"B_block{j}"] = pb
            ax[1].plot(np.arange(1, 9), b["amp"], "o-", color=C[j % 8], ms=3, label=f"{b['t'][0]:.0f}-{b['t'][1]:.0f}")
            cols[f"amp_block{j}"] = b["amp"]
        ax[0].set_xlabel("y")
        ax[0].set_ylabel("<dB_x> streamer frame, per block")
        ax[0].legend(loc="best")
        ax[1].set_yscale("log")
        ax[1].set_xlabel("k_y")
        ax[1].set_ylabel("sqrt(a_k^2 + b_k^2)")
        ax[1].legend(loc="best")
        xb = np.arange(len(bl))
        cs = [b["coherence_k2_streamer"] for b in bl]
        cl = [b["coherence_k2_lab"] for b in bl]
        ax[2].plot(xb, cs, "o-", color=C[0], label="k_y = 2 coherence, streamer frame")
        ax[2].plot(xb, cl, "s-", color=C[1], label="k_y = 2 coherence, lab frame")
        ax[2].set_ylim(0, 1)
        ax[2].set_xticks(xb, [f"{b['t'][0]:.0f}-\n{b['t'][1]:.0f}" for b in bl])
        ax[2].legend(loc="best")
        cols.update(block=xb, coh_streamer=cs, coh_lab=cl)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fl.append(finish(fig, out, "A6_blocks", stamp, cols, pdf))

    # ---------------- A7 ACF
    if "acf" in P:
        m = (t1 >= w[0] - 1e-9) & (t1 <= w[1] + 1e-9)
        dtr = float(np.median(np.diff(t1[m])))
        fig, ax = plt.subplots(1, 1, figsize=(7, 4))
        nl = min(len(P["acf"][1]), int(200 / dtr))
        s = np.arange(nl) * dtr
        cols = dict(lag=s)
        for k in range(1, 5):
            ti = N[f"A7_tau_int_k{k}"]["value"]
            ax.plot(s, P["acf"][k][:nl], color=C[k - 1], label=f"|c_{k}|^2: tau_int {ti if ti is None else round(ti, 1)}, "
                                                                f"tau_1/e {N[f'A7_tau_e_k{k}']['value'] and round(N[f'A7_tau_e_k{k}']['value'], 1)}")
            cols[f"acf_k{k}"] = P["acf"][k][:nl]
        ax.axhline(np.exp(-1), color=GREY, lw=0.5, ls=":")
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_xlabel("lag [R/v_A]")
        ax.set_ylabel("autocorrelation of |c_k(dB_x)|^2")
        ax.legend(loc="upper right")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fl.append(finish(fig, out, "A7_memory", stamp, cols, pdf))
    return fl


# ============================================================================================== campaign
TIER_FILL = {"T1": True, "T2": False}       # T1 filled, T2 open markers (campaign figures); other tiers filled


def _filled(r):
    return TIER_FILL.get(r.get("tier"), True)


def _tier_legend(a):
    """proxy legend entries for the tier fill (appended to the axes' handles)."""
    from matplotlib.lines import Line2D
    h, l = a.get_legend_handles_labels()
    h += [Line2D([], [], marker="o", ls="", color=GREY, mfc=GREY, ms=5),
          Line2D([], [], marker="o", ls="", color=GREY, mfc="none", ms=5)]
    l += ["T1 (filled)", "T2 (open)"]
    return h, l


ORIGIN_MARK = {"line": ("o", C[0]), "kick E1": ("s", C[1]), "kick E0.3": ("D", C[2]), "prod4": ("^", C[6]),
               "continuation": ("v", C[3]), "other": ("x", GREY)}


def campaign_figures(rows, lines, out, stamp, pdf=False):
    """rows: list of summary dicts (kP, kb, origin, dbx_max, dbx_max_err, n, Q, Q_err, tau2, resid, run_id);
    lines: {line: [run_id in order, donor first]}."""
    fl = []
    kps = sorted({r["kP"] for r in rows})
    nc = min(4, len(kps))
    nr = int(np.ceil(len(kps) / nc))
    # decayed runs have no level, no Q and no meaningful window statistics: crosses on the lower edge of each panel (at
    # their kappa_beta, or <max_y dBx> in C3), never points; still listed in every figure's csv (column verdict)
    dead = [r for r in rows if r.get("verdict") == "decayed"]
    rows_all, rows = rows, [r for r in rows if r.get("verdict") != "decayed"]
    byid = {r["run_id"]: r for r in rows}       # C1 arrows of a line end at its last live member

    def mark_dead(a, sel, xkey="kb", lab=True):
        s = [r for r in sel if r.get(xkey) is not None]
        for fill in (True, False):
            x = [r[xkey] for r in s if _filled(r) == fill]
            if x:
                a.plot(x, [0.03] * len(x), "X" if fill else "x", color=INK, ms=6, mew=1.2, ls="none", clip_on=False,
                       transform=a.get_xaxis_transform(), label="decayed" if lab else None, zorder=5)
                lab = False

    def panels():
        fig, ax = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.9 * nr), squeeze=False)
        for a in ax.flat[len(kps):]:
            a.set_visible(False)
        return fig, ax

    def scatter_by_origin(a, sel, ykey, ekey=None, lab=True):
        for org, (mk, col) in ORIGIN_MARK.items():
            for fill in (True, False):
                s = [r for r in sel if r["origin"] == org and r.get(ykey) is not None and _filled(r) == fill]
                if not s:
                    continue
                x = [r["kb"] for r in s]
                yv = [r[ykey] for r in s]
                ye = [r.get(ekey) or 0 for r in s] if ekey else None
                a.errorbar(x, yv, yerr=ye, fmt=mk, color=col, mfc=col if fill else "none", ms=5, lw=0.8,
                           label=org if (lab and fill) or (lab and not any(_filled(r) for r in sel
                                                                            if r["origin"] == org)) else None,
                           capsize=2)

    # C1: <max_y dBx> and n vs kb
    fig, ax = panels()
    cols = {k: [r.get(k) for r in rows_all] for k in ("run_id", "origin", "tier", "kP", "kb", "dbx_max", "dbx_max_err", "n",
                                                      "verdict", "t_decay", "transient_level", "transient_dbx_max")}
    for i, kp in enumerate(kps):
        a = ax.flat[i]
        sel = [r for r in rows if r["kP"] == kp]
        scatter_by_origin(a, sel, "dbx_max", "dbx_max_err", lab=(i == 0))
        a.plot([r["kb"] for r in sel], [r["n"] for r in sel], "_", color=INK, ms=9, mew=1.2,
               label="n" if i == 0 else None)
        mark_dead(a, [r for r in dead if r["kP"] == kp], lab=(i == 0))
        for ln, ids in lines.items():
            pts = [byid[r] for r in ids if r in byid and byid[r]["kP"] == kp and byid[r].get("dbx_max") is not None]
            for p, q in zip(pts[:-1], pts[1:]):
                a.annotate("", xy=(q["kb"], q["dbx_max"]), xytext=(p["kb"], p["dbx_max"]),
                           arrowprops=dict(arrowstyle="->", color=GREY, lw=0.7))
        a.set_xscale("log")
        a.set_title(f"kappa_P = {kp:g}", fontsize=8)
        a.set_xlabel("kappa_beta")
        a.set_ylabel("<max_y dB_x> (bars), n (dash)")
        for n in range(0, 6):
            a.axhline(n, color=GREY, lw=0.3, ls=":")
    ax.flat[0].legend(*_tier_legend(ax.flat[0]), loc="best")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fl.append(finish(fig, out, "C1_dbx_vs_kb", stamp, cols, pdf))

    # C2: <Q/Q_MHD> vs kb coloured by n
    fig, ax = panels()
    cols = {k: [r.get(k) for r in rows_all] for k in ("run_id", "origin", "tier", "kP", "kb", "Q", "Q_err", "n", "verdict",
                                                      "t_decay", "transient_level", "transient_Q")}
    ns = sorted({r["n"] for r in rows if r.get("n") is not None})
    for i, kp in enumerate(kps):
        a = ax.flat[i]
        for n in ns:
            for fill in (True, False):
                s = [r for r in rows if r["kP"] == kp and r.get("n") == n and r.get("Q") is not None and _filled(r) == fill]
                if s:
                    a.errorbar([r["kb"] for r in s], [r["Q"] for r in s], yerr=[r["Q_err"] or 0 for r in s], fmt="o",
                               color=C[min(n, 7)], mfc=C[min(n, 7)] if fill else "none", ms=5, lw=0.8, capsize=2,
                               label=f"n = {n}" if (i == 0 and fill) else None)
        mark_dead(a, [r for r in dead if r["kP"] == kp], lab=(i == 0))
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_title(f"kappa_P = {kp:g}", fontsize=8)
        a.set_xlabel("kappa_beta")
        a.set_ylabel("<Q/Q_MHD>")
    fig.legend(*_tier_legend(ax.flat[0]), loc="upper right", ncol=len(ns) + 2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fl.append(finish(fig, out, "C2_Q_vs_kb_by_n", stamp, cols, pdf))

    # C3: <Q/Q_MHD> vs <max_y dBx>
    fig, a = plt.subplots(1, 1, figsize=(6, 4.2))
    cols = {k: [r.get(k) for r in rows_all] for k in ("run_id", "origin", "tier", "kP", "kb", "dbx_max", "dbx_max_err", "Q",
                                                      "Q_err", "verdict")}
    for org, (mk, col) in ORIGIN_MARK.items():
        labelled = False
        for fill in (True, False):
            s = [r for r in rows if r["origin"] == org and r.get("Q") is not None and r.get("dbx_max") is not None
                 and _filled(r) == fill]
            if s:
                a.errorbar([r["dbx_max"] for r in s], [r["Q"] for r in s], xerr=[r["dbx_max_err"] or 0 for r in s],
                           yerr=[r["Q_err"] or 0 for r in s], fmt=mk, color=col, mfc=col if fill else "none", ms=5,
                           lw=0.8, capsize=2, label=None if labelled else org)
                labelled = True
    a.set_yscale("log")
    mark_dead(a, dead, "dbx_max")
    a.set_xlabel("<max_y dB_x>")
    a.set_ylabel("<Q/Q_MHD>")
    a.legend(*_tier_legend(a), loc="best")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fl.append(finish(fig, out, "C3_Q_vs_dbx", stamp, cols, pdf))

    # C4: ky = 2 tau_int and rms residual vs kb
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    cols = {k: [r.get(k) for r in rows_all] for k in ("run_id", "origin", "tier", "kP", "kb", "tau2", "resid", "verdict")}
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cm = LinearSegmentedColormap.from_list("blue", ["#84b9f3", "#257de0", "#0e3d7e"])     # sequential: kappa_P
    norm = LogNorm(min(kps), max(kps)) if len(kps) > 1 else None
    for j, (key, lab_) in enumerate((("tau2", "tau_int of |c_2(dB_x)|^2 [R/v_A]"),
                                     ("resid", "rms half-period residual / rms <dB_x>"))):
        s = [r for r in rows if r.get(key) is not None]
        if s:
            from matplotlib.cm import ScalarMappable
            nrm = norm if norm is not None else (lambda v: np.full(np.shape(v), 0.6))
            for org, (mk, _) in ORIGIN_MARK.items():
                labelled = False
                for fill in (True, False):
                    so = [r for r in s if r["origin"] == org and _filled(r) == fill]
                    if so:
                        rgba = cm(nrm(np.array([r["kP"] for r in so], float)))
                        ax[j].scatter([r["kb"] for r in so], [r[key] for r in so], marker=mk, s=22, linewidths=1.0,
                                      facecolors=rgba if fill else "none", edgecolors=rgba,
                                      label=org if (j == 0 and not labelled) else None)
                        labelled = True
            if norm is not None and j == 1:
                fig.colorbar(ScalarMappable(norm=norm, cmap=cm), ax=ax[j], label="kappa_P")
        ax[j].set_xscale("log")
        mark_dead(ax[j], dead, lab=(j == 0))
        ax[j].set_xlabel("kappa_beta")
        ax[j].set_ylabel(lab_)
    leg = ax[0].legend(*_tier_legend(ax[0]), loc="best", title="marker: origin; colour: kappa_P", title_fontsize=7)
    for h in leg.legend_handles:
        try:
            h.set_color(GREY)
        except AttributeError:
            pass
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fl.append(finish(fig, out, "C4_memory_residual_vs_kb", stamp, cols, pdf))
    return fl
