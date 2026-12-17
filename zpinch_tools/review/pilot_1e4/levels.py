#!/usr/bin/env python3
"""Section 3: level changes of max_y dBx. The 50-R/vA running median m(t) (stationarity.running_median); the level is an
integer; a change (t, from, to) = first record at which m has left level +- 0.5 and stays beyond that half-integer for
>= HOLD = 300 R/vA; to = round(median of m over those 300). First level: round(median of m over the first 300 R/vA).
Writes levels.csv, levels_chunks.csv (500-R/vA medians) and fig3_levels_<run>.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcommon import OUT, RUNS, load, med50, nums

HOLD = 300.0


def changes(t, m, hold=HOLD):
    first = t <= t[0] + hold
    cur = int(round(float(np.median(m[first]))))
    lev0, out, pend = cur, [], None
    i, n = 0, len(t)
    while i < n:
        d = m[i] - cur
        if abs(d) <= 0.5:
            i += 1
            continue
        s = np.sign(d)
        j = i
        while j < n and (m[j] - cur) * s > 0.5:
            j += 1
        if t[min(j, n - 1)] - t[i] >= hold - 1e-6:
            w = (t >= t[i]) & (t <= t[i] + hold)
            new = int(round(float(np.median(m[w]))))
            if new == cur:
                new = cur + int(s)
            out.append((float(t[i]), cur, new))
            cur = new
            continue
        if j >= n:
            pend = (float(t[i]), cur, float(np.median(m[i:])))
        i = j
    return lev0, out, pend


def main():
    rows, chunk = ["run,t,from,to"], []
    for r in RUNS:
        D = load(r)
        t, b, c = D["t1"], D["dbx_max"], -D["dbx_min"]
        m = med50(t, b)
        lev0, ch, pend = changes(t, m)
        w = nums(r)["window"]
        print(f"{r:16s} start level {lev0}; " + (", ".join(f"{x[0]:.0f}: {x[1]}->{x[2]}" for x in ch) or "no change")
              + (f"; at the end beyond level {pend[1]} since {pend[0]:.0f} (median {pend[2]:.2f}, < 300 R/vA)" if pend else ""))
        rows += [f"{r},{x[0]:.1f},{x[1]},{x[2]}" for x in ch]
        e = np.arange(0, t[-1] + 1, 500)
        q = [float(np.median(b[(t >= a) & (t < a + 500)])) for a in e[:-1]]
        chunk.append(f"{r}," + ",".join(f"{v:.3f}" for v in q))
        print("                 ", " ".join(f"{v:.2f}" for v in q))
        fig, ax = plt.subplots(figsize=(11, 3.8))
        for k in range(0, int(np.ceil(max(b.max(), c.max()))) + 1):
            ax.axhline(k, color="0.75", lw=0.8, zorder=0)
        ax.axvspan(*w, color="0.93", zorder=-1, label=f"window [{w[0]:.0f}, {w[1]:.0f}]")
        ax.plot(t, b, color="#9ecae1", lw=0.4)
        ax.plot(t, c, color="#fdd0a2", lw=0.4)
        ax.plot(t, m, color="#08519c", lw=1.3, label=r"max$_y$ $\delta\bar B_x$ (50-R/v$_A$ median)")
        ax.plot(t, med50(t, c), color="#d94801", lw=1.0, label=r"$-$min$_y$ $\delta\bar B_x$ (50-R/v$_A$ median)")
        for x in ch:
            ax.axvline(x[0], color="k", ls=":", lw=1)
            ax.annotate(f"{x[1]}→{x[2]}", (x[0], -0.15), fontsize=8, ha="left", va="bottom")
        pe = nums(r, old=True)["A1"]["t_range_1d"][1]
        ax.axvline(pe, color="green", ls="--", lw=1, label=f"previous end {pe:.0f}")
        ax.set(xlim=(0, t[-1]), ylim=(-0.2, np.percentile(np.maximum(b, c)[t > 100], 99.9) + 0.8), xlabel=r"$t\,v_A/R$", ylabel=r"$\delta\bar B_x$ extrema", title=r)
        ax.legend(fontsize=7, loc="upper right", ncol=4)
        fig.tight_layout()
        fig.savefig(f"{OUT}/fig3_levels_{r}.png", dpi=110)
        plt.close(fig)
    open(f"{OUT}/levels.csv", "w").write("\n".join(rows) + "\n")
    open(f"{OUT}/levels_chunks.csv", "w").write("run," + ",".join(f"{a}" for a in range(0, 10000, 500)) + "\n"
                                                + "\n".join(chunk) + "\n")


if __name__ == "__main__":
    main()
