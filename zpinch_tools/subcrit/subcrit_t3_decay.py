#!/usr/bin/env python3
"""
Subcritical tooling, test 3 (chains, GPU): the decay rule inside chain_run.sh with the module thresholds.
  setup WORKDIR: campaign.py make (CLI) of two 48x24x48 subcrit chains in WORKDIR/R:
    DEC  kP 0.4, kb 0.1 (linearly stable), kick E = 0.05, auto_extend, default subcrit length (15 segments of 100);
         its inputs are edited to plain viscosity nu k^2 (kperp = kz = 0.1, power 1) so that it really decays
         (E_turb ~ exp(-0.05 t) or faster): expect check-decay "decayed" at t = 300 -> EARLY_STOP, FINAL, outcome.
    SAT  kP 2.26, kb 0.283 (A2, supercritical), kick E = 1, --t-end 600, no auto_extend: must not be stopped
         (checks at t = 100..600, including the "decaying" rule at 500 and 600).
  check WORKDIR: verdicts, EARLY_STOP text, FINAL, point.json ic / outcome, assess.log entries, and the "decaying"
    persistence (two consecutive checks) on DEC's real data and SEG_OK check times (in process, decayed rule off).
run.sh (in WORKDIR) runs setup, both chains (CAMPAIGN_PY = the branch campaign.py), check.
Copy: flucs/zpinch_tools/subcrit/.
"""
import glob
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subcrit_common as sc  # noqa: E402

TINY = ["--tier", "T1", "--grid", "48,24,48", "--nu-perp", "2e-6", "--nu-z", "1e-8", "--cadence", "test",
        "--mode", "subcrit", "--ic", "kick"]


def setup(work):
    R = os.path.join(work, "R")
    os.makedirs(R, exist_ok=True)
    py = sc.VENV_PY
    subprocess.run([py, sc.CAMPAIGN, "make", os.path.join(R, "DEC"), "--kP", "0.4", "--kb", "0.1", *TINY,
                    "--kick-energy", "0.05", "--auto-extend"], check=True)
    for f in glob.glob(os.path.join(R, "DEC", "t*", "input.toml")):
        s = open(f).read()
        s2 = re.sub(r"\[hyperdissipation\]\n.*?\n\n", "[hyperdissipation]  # TEST: plain viscosity (decay test)\n"
                    "kperp = 0.1\nkperp_power = 1\nkz = 0.1\nkz_power = 1\n\n", s, flags=re.S)
        assert s2 != s
        open(f, "w").write(s2)
    subprocess.run([py, sc.CAMPAIGN, "make", os.path.join(R, "SAT"), "--kP", "2.2627417", "--kb", "0.28284271",
                    *TINY, "--kick-energy", "1.0", "--t-end", "600"], check=True)


def check(work):
    R = sc.Report("test 3 (decay rule in chains)")
    dec, sat = os.path.join(work, "R", "DEC"), os.path.join(work, "R", "SAT")
    es = open(os.path.join(dec, "EARLY_STOP")).read().strip() if os.path.exists(os.path.join(dec, "EARLY_STOP")) else ""
    R.check("DEC: EARLY_STOP 'decayed t=300'", es.startswith("t0300 decayed t=300"), repr(es))
    fin = open(os.path.join(dec, "FINAL")).read().strip() if os.path.exists(os.path.join(dec, "FINAL")) else ""
    R.check("DEC: FINAL with outcome decayed", "outcome decayed" in fin, fin[:160])
    segs_ok = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(dec, "t*", "SEG_OK")))
    R.check("DEC: segments t0100..t0300 done, t0400 not run", segs_ok == ["t0100", "t0200", "t0300"] and
            not os.path.exists(os.path.join(dec, "t0400", "run.log")), str(segs_ok))
    p = json.load(open(os.path.join(dec, "point.json")))
    oc = p.get("outcome", {})
    keys = {"verdict", "t_decay", "window", "Q_over_QMHD", "dbx_max", "n", "frac_near_n", "trend500", "e_turb0",
            "e_turb_ref", "t_ref"}
    R.check("DEC: outcome verdict decayed, t_decay 300, all fields, reference E_turb(50)", oc.get("verdict") == "decayed"
            and oc.get("t_decay") == 300.0 and keys <= set(oc) and oc.get("t_ref") == 50.0 and
            (oc.get("e_turb_ref") or 0) > 0 and oc["e_turb_end"] < 1e-3 * oc["e_turb_ref"] and oc.get("window", [0])[0] >= 50,
            f"missing {sorted(keys - set(oc))}; E_turb(0) {oc.get('e_turb0', 0):.3e}, E_turb(50) "
            f"{oc.get('e_turb_ref') or 0:.3e} -> {oc.get('e_turb_end', 0):.3e}; window {oc.get('window')}")
    er = p.get("e_ref", {})
    R.check("DEC: point.json e_ref 238.4293 with definition; kick energy / E_ref recorded",
            er.get("value") == 238.4293 and "definition" in er and er.get("run", "").endswith("P04B09-T2-k8") and
            abs(p.get("ic", {}).get("kick", {}).get("energy_over_e_ref", 0) - 0.05 / 238.4293) < 1e-15,
            f"e_ref {er.get('value')} window {er.get('window')}; energy_over_e_ref "
            f"{p.get('ic', {}).get('kick', {}).get('energy_over_e_ref')}")
    ic = p.get("ic", {})
    R.check("DEC: ic provenance (kick, E 0.05, seed, partition)", ic.get("type") == "kick" and
            ic.get("kick", {}).get("energy") == 0.05 and ic["kick"].get("partition") == [0.25] * 4, str(ic)[:160])
    # persistence wiring on the real DEC data (in process, nothing written): check_times = SEG_OK end times; with the
    # "decayed" rule disabled (DECAY_FRAC 0) and DECAYING_T_MIN 200, "decaying" holds at 200 and 300 but fires only at
    # the second consecutive check (300); at checks [100, 200] it is pending
    camp = sc.campaign()
    ct = camp.check_times(dec)
    sd = camp.subcrit_series(dec, p)
    keep = camp.DECAY_FRAC, camp.DECAYING_T_MIN
    camp.DECAY_FRAC, camp.DECAYING_T_MIN = 0.0, 200.0
    try:
        single = [camp.decay_verdict(sd, x)[0] for x in ct]
        v2, i2 = camp.decay_verdict_checked(sd, ct[:2])
        v3, i3 = camp.decay_verdict_checked(sd, ct[:3])
    finally:
        camp.DECAY_FRAC, camp.DECAYING_T_MIN = keep
    R.check("DEC: persistence (decayed off, DECAYING_T_MIN 200): single checks [None, decaying, decaying]; two "
            "consecutive: pending at 200, fires at 300", len(ct) == 3 and max(abs(a - b) for a, b in zip(ct, (100, 200, 300))) < 0.1 and
            single == [None, "decaying", "decaying"] and v2 is None and i2.get("decaying_pending") and v3 == "decaying",
            f"check_times {ct}; single {single}; at 200 {v2} (pending {i2.get('decaying_pending')}); at 300 {v3} "
            f"(rate {i3.get('rate', float('nan')):.3e})")
    al = open(os.path.join(dec, "assess.log"), encoding="utf-8", errors="replace").read()
    R.info("DEC assess.log: " + " | ".join(x[20:140] for x in al.strip().splitlines()))
    # SAT
    R.check("SAT: no EARLY_STOP", not os.path.exists(os.path.join(sat, "EARLY_STOP")))
    segs_ok = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(sat, "t*", "SEG_OK")))
    R.check("SAT: all 6 segments done", len(segs_ok) == 6, str(segs_ok))
    al = open(os.path.join(sat, "assess.log"), encoding="utf-8", errors="replace").read().strip().splitlines() if \
        os.path.exists(os.path.join(sat, "assess.log")) else []
    nnone = sum(" check-decay none " in x for x in al)
    R.check("SAT: six checks, all 'none'", nnone == 6 and len(al) == 6, f"{nnone} none of {len(al)}")
    for x in al[-2:]:
        R.info("SAT " + x[20:200])
    cfg = json.load(open(os.path.join(sat, "point.json")))
    s = camp.subcrit_series(sat, cfg)
    R.info(f"SAT: E_turb(0) {s['e_turb0']:.3f}, <E_turb> t>=300 {s['E_turb'][s['t'] >= 300].mean():.3f}, "
           f"<max_y dBx> t>=300 {s['dbx'][s['t'] >= 300].mean():.3f}")
    return R.done(os.path.join(work, "result.txt"))


if __name__ == "__main__":
    what, work = sys.argv[1], os.path.abspath(sys.argv[2])
    if what == "setup":
        setup(work)
    else:
        sys.exit(check(work))
