#!/usr/bin/env python3
"""Section 2: one row per round-2 run at its end, with the values at the previous end (t = 1e4, Stage A outputs of
2026-12-17 04:04: OLD) for the extended runs. Writes table.csv (every value, new and prev_ columns) and table.md (the same in five blocks)."""
import csv

from rcommon import NEW, OUT, PILOT, RUNS, nums

P = lambda x, f=".3g": "-" if x is None else format(x, f)


def row(r, old=False):
    J = nums(r, old)
    N, A = J["numbers"], J["A1"]
    a8, T = N["A8"], N["A8"]["tests"]
    v = lambda k, s="value": (N.get(k) or {}).get(s)
    d = dict(t_end=A["t_range_1d"][1], verdict=(A["outcome"] or {}).get("verdict"), rules=a8["rules_version"],
             rules_source=a8.get("rules_source", "module defaults (not recorded)").split(" (")[0], a8_w0=a8["window"][0], a8_w1=a8["window"][1], length=a8["length"],
             failing="+".join(a8["failing"]) or "-", tau_Q=T["memory"]["tau_Q"], tau_c1=T["memory"]["tau_c1"], n_tau=T["memory"]["n_tau"],
             zQ=T["drift_Q"]["z"], relQ=T["drift_Q"]["rel"], zdbx=T["drift_dbx"]["z"], ddbx=T["drift_dbx"]["change"],
             switches=T["switches"]["switches"], med_range=T["switches"]["range"])
    for k in ("Q", "dbx", "ln_c1sq"):
        m = a8["mser"][k]
        d["mser_" + k] = f"{m[0]:.0f}" + ("c" if m[1] else "")
    d["qQ"] = " ".join(P(x[0]) for x in a8["quarters"]["Q"])
    d["qdbx"] = " ".join(P(x[0], ".2f") for x in a8["quarters"]["dbx"])
    w = J["window"]
    d.update(w0=w[0], w1=w[1], Q=v("Q_over_QMHD"), Q_err=v("Q_over_QMHD", "error"), dbx=v("dbx_max"), dbx_err=v("dbx_max", "error"),
             neg=v("dbx_negmin"), neg_err=v("dbx_negmin", "error"), n=v("n"), frac=v("frac_near_n"),
             tr_stat=v("streamer_trend_stat_slope"), tr_stat_e=v("streamer_trend_stat_slope", "error"),
             tr_last=v("streamer_trend_last_slope"), tr_last_e=v("streamer_trend_last_slope", "error"),
             phdrift=v("phase_drift"), phdrift_e=v("phase_drift", "error"), rms25=v("phase_inc_rms_25"), fjump=v("phase_frac_jump25"),
             resid=v("A6_residual_rms_ratio"), even=v("A6_even_share"), nblk=v("A6_se_block", "n_blocks"),
             terr=" ".join(f"{x['value']:+.2f}({x['width']:.2f})" for x in N["A6_terraces"]["value"]),
             tau1=v("A7_tau_int_k1"), tau2=v("A7_tau_int_k2"))
    d["kb"], d["tier"], d["ic"] = A["kb"], A["tier"], A["ic_type"] + (f" E{A['kick_energy_over_e_ref']:.1g}" if A.get("kick_energy_over_e_ref") else
                                                                       f" < {A['donor']}" if A.get("donor") else "")
    return d


def main():
    R = {r: (row(r), None if r in NEW else row(r, True)) for r in RUNS}
    keys = list(R[RUNS[0]][0])
    with open(f"{OUT}/table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", *keys, *["prev_" + k for k in keys]])
        for r in RUNS:
            w.writerow([r, *[R[r][0][k] for k in keys], *[("" if R[r][1] is None else R[r][1][k]) for k in keys]])
    L = []

    def block(title, head, fn):
        L.extend([f"**{title}**", "", "| run | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"])
        for r in RUNS:
            n, o = R[r]
            L.append(f"| {r} | " + " | ".join(str(x) for x in fn(n, o)) + " |")
        L.append("")
    np_ = lambda n, o, f: f(n) if o is None else f"{f(n)} ({f(o)})"
    block("2a. Runs, outcomes, A8 window and tests; in brackets: at the previous end",
          ["κ_β", "tier", "ic", "end (prev.)", "outcome (prev.)", "A8 window", "length", "τ_Q / τ_c1", "window/τ", "Q drift z, rel", "dBx drift z, change",
           "switches, median range", "failing (prev.)"],
          lambda n, o: [f"{n['kb']:.4g}", n["tier"], n["ic"], np_(n, o, lambda d: f"{d['t_end']:.0f}"), np_(n, o, lambda d: d["verdict"]), f"[{n['a8_w0']:.0f}, {n['a8_w1']:.0f}]",
                        np_(n, o, lambda d: f"{d['length']:.0f}"), np_(n, o, lambda d: f"{P(d['tau_Q'], '.0f')}/{P(d['tau_c1'], '.0f')}"),
                        np_(n, o, lambda d: P(d["n_tau"], ".1f")), np_(n, o, lambda d: f"{d['zQ']:.1f}, {d['relQ']:+.1%}"),
                        np_(n, o, lambda d: f"{d['zdbx']:.1f}, {d['ddbx']:+.3f}"), np_(n, o, lambda d: f"{d['switches']}, {d['med_range']:.2f}"),
                        np_(n, o, lambda d: d["failing"])])
    block("2b. MSER points (c = at MSER's cap of half the series) and quarter means over the A8 window (run's end)",
          ["MSER Q / dBx / ln c1²", "Q/Q_MHD quarters", "max_y dBx quarters"],
          lambda n, o: [f"{n['mser_Q']} / {n['mser_dbx']} / {n['mser_ln_c1sq']}", n["qQ"], n["qdbx"]])
    pm = lambda d, a, f: f"{format(d[a], f)} ± {format(d[a + '_err'], '.2g')}"
    block("2c. Window averages (outcome window); in brackets: at the previous end",
          ["window", "Q/Q_MHD", "⟨max_y dBx⟩", "⟨−min_y dBx⟩", "n", "near n", "trend ln c1² stat, last (1e-5 per R/vA)"],
          lambda n, o: [f"[{n['w0']:.0f}, {n['w1']:.0f}]", np_(n, o, lambda d: pm(d, "Q", ".3g")), np_(n, o, lambda d: pm(d, "dbx", ".3f")),
                        np_(n, o, lambda d: pm(d, "neg", ".3f")), np_(n, o, lambda d: d["n"]), np_(n, o, lambda d: f"{d['frac']:.0%}"),
                        np_(n, o, lambda d: f"{d['tr_stat'] * 1e5:.2f}±{d['tr_stat_e'] * 1e5:.2f}, {d['tr_last'] * 1e5:.1f}±{d['tr_last_e'] * 1e5:.1f}")])
    block("2d. A5 phase, A6 profile, A7 memory; in brackets: at the previous end",
          ["drift (1e-3 rad per R/vA)", "rms Δφ₁(25)", "frac >0.3 rad", "half-period residual", "even share", "terraces: value(width)", "blocks",
           "τ_int c1² / c2²"],
          lambda n, o: [np_(n, o, lambda d: f"{d['phdrift'] * 1e3:.2f}±{d['phdrift_e'] * 1e3:.2f}"), np_(n, o, lambda d: P(d["rms25"], ".3f")),
                        np_(n, o, lambda d: f"{d['fjump']:.0%}"), np_(n, o, lambda d: f"{d['resid']:.1%}"), np_(n, o, lambda d: f"{d['even']:.2%}"),
                        n["terr"], n["nblk"], np_(n, o, lambda d: f"{P(d['tau1'], '.0f')}/{P(d['tau2'], '.0f')}")])
    L.extend(["**2e. FINAL lines (verbatim)**", "", "```"] + [open(f"{PILOT}/{r}/FINAL").read().strip() for r in RUNS] + ["```", ""])
    s = sorted({(R[r][0]["rules"], R[r][0]["rules_source"]) for r in RUNS}), sorted({(R[r][1]["rules"], R[r][1]["rules_source"]) for r in RUNS if R[r][1]})
    L.append(f"A8 rules at the ends: {s[0]}; at the previous ends (Stage A outputs of 17 Dec 04:04): {s[1]}.")
    open(f"{OUT}/table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
