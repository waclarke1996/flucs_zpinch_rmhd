"""
Campaign outputs (OUT/<campaign>/_campaign/): summary.csv (one row per run), figures C1-C4, and for prod4-type runs
the flux table (flux_table_stageA.csv: make_flux_table.py's columns, filled from the Stage A numbers on the assess
window, plus the two-state numbers). Reads only the per-run numbers.json files written by stage_a.
"""
import glob
import json
import os

import numpy as np

from . import figs

FLUX_COLS = ("chain_id,kappaP,kappaBeta,Q_tot,Q_tot_err,Q_es,Q_es_err,Q_em,Q_em_err,Q_tot_over_QMHD,flags,window,"
             "t_avg_start,t_avg_end,t_chain_end,tau_int,n_eff,drift_z,drift_rel,branch,init,init_amplitude,"
             "continued_from,solver_tag,kappaB,Lx,Ly,Lz,nx,ny,nz,perpvisc,perpvisc_power,parvisc,parvisc_power,maxcfl,"
             "dt_max,run_ids,files,notes").split(",")
TWO_COLS = ["Q_tot_over_QMHD_err", "f_high", "T_H", "T_L", "f_cls", "Q_H", "Q_L", "E_H", "E_L", "switches",
            "residences"]


def origin(A1):
    """line member / kick E1 / kick E0.3 / continuation / prod4 (from point.json via A1)."""
    if A1["kind"] == "prod4":
        return "prod4"
    if A1.get("line"):
        return "line"
    if A1.get("ic_type") == "kick":
        e = A1.get("kick_energy_over_e_ref")
        if e is not None and abs(e - 1.0) < 1e-6:
            return "kick E1"
        if e is not None and abs(e - 0.3) < 1e-6:
            return "kick E0.3"
        return "other"
    return "continuation" if A1.get("ic_type") else "other"


def load_numbers(camp_out):
    out = []
    for f in sorted(glob.glob(os.path.join(camp_out, "*", "numbers.json"))):
        if os.path.basename(os.path.dirname(f)).startswith("_"):
            continue
        out.append(json.load(open(f)))
    return out


def v(N, k, f="value"):
    x = N.get(k)
    return None if x is None else x.get(f)


def row(J):
    N, A1 = J["numbers"], J["A1"]
    oc = A1.get("outcome") or {}
    st = oc.get("streamer_trend") or {}
    r = dict(run_id=J["run_id"], kind=J["kind"], origin=origin(A1), kP=A1["kP"], kb=A1["kb"], tier=A1["tier"],
             grid="x".join(str(g) for g in A1["grid"]), line=A1.get("line"), ic_type=A1.get("ic_type"),
             kick_E_over_Eref=A1.get("kick_energy_over_e_ref"), donor=A1.get("donor"),
             verdict=oc.get("verdict") if J["kind"] == "subcrit" else A1.get("assess_last"),
             window0=J["window"][0], window1=J["window"][1], window_source=J["window_source"],
             Q=v(N, "Q_over_QMHD"), Q_err=v(N, "Q_over_QMHD", "error"), Q_tau_int=v(N, "Q_over_QMHD", "tau_int"),
             dbx_max=v(N, "dbx_max"), dbx_max_err=v(N, "dbx_max", "error"), dbx_negmin=v(N, "dbx_negmin"),
             dbx_negmin_err=v(N, "dbx_negmin", "error"), n=v(N, "n"), frac_near_n=v(N, "frac_near_n"),
             dbx_end=v(N, "dbx_end"), E_turb=v(N, "E_turb"), E_turb_err=v(N, "E_turb", "error"), E_line=v(N, "E_line"),
             E_xline=v(N, "E_xline"))
    # a decayed run (n empty): when, and the plateau it left (campaign.outcome transient)
    tr = oc.get("transient") or {}
    if oc.get("verdict") == "decayed":
        r["n"] = r["frac_near_n"] = None
    r.update(t_decay=oc.get("t_decay"), decay_rule=oc.get("decay_rule"), transient_level=tr.get("level"),
             transient_dbx_max=(tr.get("dbx_max") or [None])[0], transient_Q=(tr.get("Q_over_QMHD") or [None])[0],
             transient_t0=(tr.get("window") or [None, None])[0], transient_t1=(tr.get("window") or [None, None])[1])
    for k in range(1, 5):
        r[f"amp{k}_B"] = v(N, f"amp{k}_B")
        r[f"amp{k}_upar"] = v(N, f"amp{k}_upar")
    r.update(ratio1_abs=v(N, "ratio1_upar_B_abs"), ratio1_abs_err=v(N, "ratio1_upar_B_abs", "error"),
             ratio1_phase=v(N, "ratio1_upar_B_phase"),
             streamer_trend_stat_slope=v(N, "streamer_trend_stat_slope"),
             streamer_trend_stat_sigma=v(N, "streamer_trend_stat_slope", "error"),
             streamer_trend_last_slope=v(N, "streamer_trend_last_slope"),
             streamer_trend_last_sigma=v(N, "streamer_trend_last_slope", "error"),
             outcome_streamer_trend_stat_slope=(st.get("stat") or {}).get("slope"),
             outcome_streamer_trend_last_slope=(st.get("last") or {}).get("slope"),
             phase_drift=v(N, "phase_drift"), phase_drift_err=v(N, "phase_drift", "error"),
             phase_diffusivity=v(N, "phase_diffusivity"), msd_exponent=v(N, "phase_diffusivity", "msd_exponent"),
             phase_inc_rms_5=v(N, "phase_inc_rms_5"), phase_inc_rms_25=v(N, "phase_inc_rms_25"),
             phase_frac_jump25=v(N, "phase_frac_jump25"), phase_frac_spread25=v(N, "phase_frac_spread25"),
             phase_slip_risk=v(N, "phase_slip_risk"),
             tau2=v(N, "A7_tau_int_k2"), tau2_e=v(N, "A7_tau_e_k2"), tau2_short=v(N, "A7_tau_int_k2", "short_window"),
             tau1=v(N, "A7_tau_int_k1"), resid=v(N, "A6_residual_rms_ratio"), even_share=v(N, "A6_even_share"),
             n_terraces=v(N, "A6_n_terraces"), coh2_streamer=v(N, "A6_coherence_k2_streamer"),
             coh2_lab=v(N, "A6_coherence_k2_lab"))
    for k in ("f_high", "Q_H", "Q_L", "switches"):
        r["two_state_" + k] = v(N, "two_state_" + k)
    a8 = N.get("A8") or {}
    T8 = a8.get("tests") or {}
    r.update(a8_verdict=a8.get("verdict", a8.get("value")), a8_settled=a8.get("settled"),
             a8_rules=a8.get("rules_version"), a8_rules_source=a8.get("rules_source"),
             a8_window0=(a8.get("window") or [None, None])[0], a8_window1=(a8.get("window") or [None, None])[1],
             a8_failing=";".join(a8.get("failing") or []), a8_tau=(T8.get("memory") or {}).get("tau"),
             a8_n_tau=(T8.get("memory") or {}).get("n_tau"), a8_drift_z_Q=(T8.get("drift_Q") or {}).get("z"),
             a8_drift_rel_Q=(T8.get("drift_Q") or {}).get("rel"), a8_drift_z_dbx=(T8.get("drift_dbx") or {}).get("z"),
             a8_drift_change_dbx=(T8.get("drift_dbx") or {}).get("change"),
             a8_switches=(T8.get("switches") or {}).get("switches"),
             a8_mser_Q=((a8.get("mser") or {}).get("Q") or [None])[0],
             a8_mser_dbx=((a8.get("mser") or {}).get("dbx") or [None])[0],
             a8_mser_lnc1sq=((a8.get("mser") or {}).get("ln_c1sq") or [None])[0],
             a6_se_block=v(N, "A6_se_block"), a6_se_nblocks=v(N, "A6_se_block", "n_blocks"),
             a6_few_blocks=v(N, "A6_se_block", "few_blocks"))
    r["notes"] = " | ".join(A1.get("notes") or [])
    return r


def write_csv(path, rows, cols=None):
    cols = cols or list(rows[0]) if rows else []
    with open(path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(_cell(r.get(c)) for c in cols) + "\n")


def _cell(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.10g}"
    s = str(x)
    return '"' + s.replace('"', "'") + '"' if ("," in s or '"' in s) else s


def lines_of(root):
    """{line: [donor run_id, member run_ids in the line file's order]} from ROOT/lines/*.json."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "lines", "*.json"))):
        L = json.load(open(f))
        ids = [(L.get("donor") or {}).get("run_id")] + [p["run_id"] for p in L.get("points", [])]
        out[L.get("line", os.path.basename(f)[:-5])] = [i for i in ids if i]
    return out


def flux_rows(Js):
    rows = []
    for J in Js:
        if J["kind"] != "prod4":
            continue
        N, A1 = J["numbers"], J["A1"]
        kP, kb = A1["kP"], A1["kb"]
        qm = (2 * kb * kP) ** 1.5
        g = A1["grid"]
        r = dict(chain_id=J["run_id"], kappaP=kP, kappaBeta=kb, window="assess_t_s",
                 t_avg_start=J["window"][0], t_avg_end=J["window"][1], t_chain_end=A1["t_range_0d"][1],
                 tau_int=v(N, "Q_over_QMHD", "tau_int"), n_eff=v(N, "Q_over_QMHD", "n_eff"),
                 drift_z=v(N, "Q_drift_z"), drift_rel=v(N, "Q_drift_z", "drift_rel"), branch="noise", init="noise",
                 solver_tag="FLUCS", kappaB=1.0, Lx=4 * np.pi, Ly=2 * np.pi, Lz=2 * np.pi,
                 perpvisc=A1["nu_perp"], perpvisc_power=4.0, parvisc=A1["nu_z"], parvisc_power=4.0,
                 run_ids=J["run_id"], files="(FLUCS run-time outputs; zp_analysis Stage A)")
        # nx/ny/nz as in make_flux_table (solved mode counts per direction: kx both signs, ky both signs, kz both)
        r["nx"], r["ny"], r["nz"] = 2 * ((g[0] - 1) // 3) + 1, 2 * ((g[1] - 1) // 3) + 1, 2 * ((g[2] - 1) // 3) + 1
        for key, col in (("Q_over_QMHD", "Q_tot"), ("Q_es_over_QMHD", "Q_es"), ("Q_em_over_QMHD", "Q_em")):
            val, err = v(N, key), v(N, key, "error")
            r[col] = None if val is None else val * qm
            r[col + "_err"] = None if err is None else err * qm
        r["Q_tot_over_QMHD"] = v(N, "Q_over_QMHD")
        r["Q_tot_over_QMHD_err"] = v(N, "Q_over_QMHD", "error")
        last = A1.get("assess_last") or ""
        flags = []
        if "EARLY_STOP" in last:
            flags.append("early_stop")
        if "open:" in last:
            flags.append("cap_open")
        r["flags"] = ";".join(flags)
        r["notes"] = last.split(": ", 1)[-1] if last else ""
        for k in ("f_high", "T_H", "T_L", "f_cls", "Q_H", "Q_L", "E_H", "E_L", "switches"):
            r[k] = v(N, "two_state_" + k)
        r["residences"] = " ".join(v(N, "two_state_residences") or [])
        rows.append(r)
    return rows


def campaign_outputs(root, camp_out, out_root, stamp, pdf=False):
    """write OUT/<campaign>/_campaign/{summary.csv, flux_table_stageA.csv, figs}; returns list of files written."""
    Js = load_numbers(camp_out)
    cdir = os.path.join(camp_out, "_campaign")
    os.makedirs(os.path.join(cdir, "figs"), exist_ok=True)
    rows = [row(J) for J in Js]
    written = []
    if rows:
        write_csv(os.path.join(cdir, "summary.csv"), rows)
        written.append("summary.csv")
    fr = flux_rows(Js)
    if fr:
        write_csv(os.path.join(cdir, "flux_table_stageA.csv"), fr, FLUX_COLS + TWO_COLS)
        written.append("flux_table_stageA.csv")
    # comparison points from other analysed campaigns at the same kappa_P (figures only)
    kps = {r["kP"] for r in rows}
    ids = {r["run_id"] for r in rows}
    extra = []
    for other in sorted(glob.glob(os.path.join(out_root, "*"))):
        if os.path.abspath(other) == os.path.abspath(camp_out) or os.path.basename(other).startswith("_"):
            continue
        for J in load_numbers(other):
            rr = row(J)
            if rr["kP"] in kps and rr["run_id"] not in ids:
                extra.append(rr)
    fl = figs.campaign_figures(rows + extra, lines_of(root), os.path.join(cdir, "figs"), stamp, pdf)
    written += [os.path.join("figs", f) for f in fl]
    with open(os.path.join(cdir, "README.txt"), "w") as fh:
        fh.write(f"campaign outputs for {root}\n{stamp}\nruns: {len(rows)}; comparison points from other campaigns "
                 f"(figures only): {', '.join(r['run_id'] for r in extra) or 'none'}\nfiles: {', '.join(written)}\n"
                 "flux_table_stageA.csv: make_flux_table.py columns (Q_tot = Q/Q_MHD x Q_MHD, Q_MHD = (2 kb kP)^1.5; "
                 "window = the assess window t_s..t_end, NOT make_flux_table's MSER window; nx/ny/nz = solved mode counts "
                 "as make_flux_table) + two-state columns.\n")
    return written
