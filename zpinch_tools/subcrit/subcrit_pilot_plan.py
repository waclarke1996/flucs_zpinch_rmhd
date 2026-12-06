#!/usr/bin/env python3
"""
Subcritical pilot plan (DRY: prints the run list, GPU-h per GPU type, disk and the commands; creates nothing).
Speeds: ms/step from zpinch_tools/stage4a/speed.txt (production diagnostics, Stage 4a STEP 4); steps per R/vA measured
in runs/subcrit_speed (T1 continuation P04B09-T2 -> P04B08 and T1 E_ref kick at P04B05, H200) and passed here.
Usage: python subcrit_pilot_plan.py --spr-cont S --spr-kick S [--e-ref E]
Copy: flucs/zpinch_tools/subcrit/.
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--spr-cont", type=float, required=True, help="steps per R/vA, continuation start (T1)")
ap.add_argument("--spr-kick", type=float, required=True, help="steps per R/vA, E_ref kick start (T1)")
ap.add_argument("--e-ref", type=float, default=238.4293)
a = ap.parse_args()

MS = {"T1": dict(h200=9.5, a100=21.9, rtx=61.8), "T2": dict(h200=18.9, a100=40.8, rtx=125.8)}
DISK_STATE = dict(T1=0.080, T2=0.159)
DISK_OUT = dict(T1=0.0144, T2=0.0177)      # GB per 100 R/vA (incl. kyenv)
DISK_FIXED = 0.003
kb = lambda m: 0.05 / np.sqrt(2) * 2 ** (m / 2)  # noqa: E731
LEN = dict(decayed=300.0, decaying=500.0, nominal=1500.0, max_kick=4500.0, max_cont=4300.0)


def cost(tier, spr, t):
    return {g: t * spr * ms / 1e3 / 3600 for g, ms in MS[tier].items()}


def disk(tier, t, donor_gb):
    return DISK_STATE[tier] + DISK_OUT[tier] * t / 100 + DISK_FIXED + donor_gb


runs = []   # (run_id, tier, spr, what)
for m in range(8, -1, -1):
    runs.append((f"L04-B{m:02d}-T1", "T1", a.spr_cont, f"line (kb {kb(m):.4g})"))
for m in (5, 3):
    runs += [(f"K-P04B{m:02d}-E1-T1", "T1", a.spr_kick, f"kick E_ref (kb {kb(m):.4g})"),
             (f"K-P04B{m:02d}-E03-T1", "T1", a.spr_kick, "kick 0.3 E_ref"),
             (f"KS-P04B{m:02d}-T1", "T1", a.spr_kick, "kick E_ref + streamer A 1.2 R 9")]
runs.append(("K-P04B05-E1-T2", "T2", a.spr_kick, "T2 repeat of K-P04B05-E1 (resolution)"))

print(f"{'run':18s} {'what':38s} {'GPU-h at 1500 R/vA: h200 / a100 / rtx':>40s}  disk GB (1500)")
for rid, tier, spr, what in runs:
    c = cost(tier, spr, LEN["nominal"])
    dgb = 0.152 if rid == "L04-B08-T1" else (0.08 if rid.startswith("L04") else 0.0)
    print(f"{rid:18s} {what:38s} {c['h200']:12.1f} / {c['a100']:6.1f} / {c['rtx']:6.1f}   {disk(tier, 1500, dgb):.3f}")

kicks = [r for r in runs if not r[0].startswith("L04")]
k_nom = {g: sum(cost(r[1], r[2], LEN["nominal"])[g] for r in kicks) for g in MS["T1"]}
k_max = {g: sum(cost(r[1], r[2], LEN["max_kick"])[g] for r in kicks) for g in MS["T1"]}
per_line = {g: cost("T1", a.spr_cont, LEN["nominal"])[g] for g in MS["T1"]}
per_line_max = {g: cost("T1", a.spr_cont, LEN["max_cont"])[g] for g in MS["T1"]}
per_dec = {g: cost("T1", a.spr_cont, LEN["decayed"])[g] for g in MS["T1"]}
print("\nScenarios (GPU-h; h200 / a100 / rtx):")
print(f"  7 kick runs (6 T1 + 1 T2), all 1500 R/vA:          {k_nom['h200']:.0f} / {k_nom['a100']:.0f} / {k_nom['rtx']:.0f}")
print(f"  7 kick runs, all extended to the cap (4500):       {k_max['h200']:.0f} / {k_max['a100']:.0f} / {k_max['rtx']:.0f}")
for ns, lab in ((1, "edge at B08 (1 scan + 2 bisection)"), (4, "edge at B05 (4 scan + 2 bisection)"),
                (9, "no edge (9 scan points)")):
    nb = 2 if ns < 9 else 0
    # saturated members 1500 each, the decayed edge point ~300, bisection points 1500 (one may decay: 300)
    h = {g: (ns - (1 if nb else 0)) * per_line[g] + (per_dec[g] if nb else 0) + nb * per_line[g] for g in MS["T1"]}
    print(f"  line L04, {lab:38s} {h['h200']:.0f} / {h['a100']:.0f} / {h['rtx']:.0f}"
          f"   (wall on one H200 ~{h['h200'] / 24:.1f} d)")
print(f"  per line member: 1500 R/vA {per_line['h200']:.1f} h H200; worst case (cap 4300) {per_line_max['h200']:.1f} h")
print(f"\nkick energies: E_ref = {a.e_ref:.4f}, 0.3 E_ref = {0.3 * a.e_ref:.4f};  kb B08 {kb(8)!r} B05 {kb(5)!r} "
      f"B03 {kb(3)!r}")
print("kb list for line-make: " + ",".join(repr(float(kb(m))) for m in range(8, -1, -1)))
