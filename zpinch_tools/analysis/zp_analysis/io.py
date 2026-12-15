"""
Run discovery, inventory, reading and cache.

A run is a chain folder RUN/ with segments RUN/tNNNN/ (campaign.py layout): RUN/point.json, per segment input.toml,
output.<name>.nc, SEG_OK (written by chain_run.sh when the segment finished and validated: "t_end date").
By default only SEG_OK segments are read (as campaign.py's subcrit_series / assess). include_running adds the
first segment without SEG_OK after the last SEG_OK one (the running segment; may be mid-write): it is validated by
reading it alone, and dropped (with the reason in the inventory) if that fails.

All data are read through flucs...zpinch_readers (load_diag, mean_profiles, duplicate_mask, timed_period); the only
direct netCDF4 access is the per-record step size `dt` (a group variable, not a diagnostic: read as f_analyse.py does).
"""
import glob
import json
import os
import re
import time

import numpy as np

from .env import mods

SEG_RE = re.compile(r"^t\d{4,5}$")      # t0100 .. t9900, t10000 .. t99999 (reopened subcritical runs)
FILES = ("0d", "1d", "maps", "kpar", "slices", "kyt", "kytavg", "shells", "kyenv")


def seg_names(run):
    """segment folder names in chain order (numeric: t9900 before t10000; as campaign.seg_names)."""
    return sorted((d for d in os.listdir(run) if SEG_RE.match(d) and os.path.isdir(os.path.join(run, d))),
                  key=lambda d: int(d[1:]))


def read_point(run):
    p = os.path.join(run, "point.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def run_kind(cfg):
    """'subcrit' (point.json mode = subcrit, has ic / outcome) or 'prod4' (none of these)."""
    return "subcrit" if (cfg.get("mode") == "subcrit" or "ic" in cfg) else "prod4"


def _seg_ok_time(path):
    try:
        return float(open(path).read().split()[0])
    except Exception:
        return None


def _git_by_seg(run):
    out = {}
    p = os.path.join(run, "flucs_git.txt")
    if os.path.exists(p):
        for line in open(p):
            w = line.split()
            if len(w) >= 3:
                out[w[1]] = w[2][:7]
    return out


def file_stat(p):
    st = os.stat(p)
    return dict(path=p, size=int(st.st_size), mtime=float(st.st_mtime))


def select_segments(run, include_running=False):
    """
    (used, inventory_notes): used = list of segment dicts {name, dir, ok, t_ok} to read, in chain order.
    Default: the SEG_OK segments. include_running: plus the first non-SEG_OK segment after the last SEG_OK one,
    if it holds an output.0d.nc (validated later by validate_running).
    """
    names = seg_names(run)
    segs = []
    for n in names:
        d = os.path.join(run, n)
        ok = os.path.exists(os.path.join(d, "SEG_OK"))
        segs.append(dict(name=n, dir=d, ok=ok, t_ok=_seg_ok_time(os.path.join(d, "SEG_OK")) if ok else None))
    used = [s for s in segs if s["ok"]]
    notes = []
    not_ok = [s for s in segs if not s["ok"]]
    if include_running and not_ok:
        last_ok = max([i for i, s in enumerate(segs) if s["ok"]], default=-1)
        cand = segs[last_ok + 1] if last_ok + 1 < len(segs) else None
        if cand is not None and not cand["ok"] and os.path.exists(os.path.join(cand["dir"], "output.0d.nc")):
            used.append(dict(cand, running=True))
    for s in not_ok:
        if not any(u["name"] == s["name"] for u in used):
            notes.append(f"{s['name']}: no SEG_OK, not read")
    return used, notes


def paths(segs, o):
    """output.<o>.nc of the given segments that exist (as f_analyse.files)."""
    return [os.path.join(s["dir"], f"output.{o}.nc") for s in segs
            if os.path.exists(os.path.join(s["dir"], f"output.{o}.nc"))]


def validate_running(segs, notes):
    """read the running segment's 0d and 1d alone; drop it (note why) if that fails or it holds no record."""
    rd = mods()["rd"]
    run_seg = [s for s in segs if s.get("running")]
    if not run_seg:
        return segs
    s = run_seg[0]
    try:
        t0, _ = rd.load_diag(paths([s], "0d"), "energy", ["E"])
        p1 = paths([s], "1d")
        t1 = rd.load_diag(p1, "zp_profiles", ["line_y"])[0] if p1 else np.zeros(0)
        if len(t0) == 0:
            raise ValueError("no 0d record yet")
        notes.append(f"{s['name']}: running segment included (0d to t = {t0[-1]:.3f}, 1d records {len(t1)})")
        return segs
    except Exception as e:
        notes.append(f"{s['name']}: running segment dropped ({type(e).__name__}: {str(e)[:80]})")
        return [x for x in segs if not x.get("running")]


def inventory(run, segs, notes):
    """
    per-segment inventory: files present (size, mtime), record counts before / after de-duplication and t range of
    the 0d and 1d outputs, SEG_OK time, flucs git hash (flucs_git.txt), gaps to the previous segment.
    """
    rd = mods()["rd"]
    git = _git_by_seg(run)
    rows, prev = [], {}
    for s in segs:
        r = dict(name=s["name"], seg_ok=s["t_ok"], running=bool(s.get("running")), flucs_git=git.get(s["name"]),
                 files={}, missing=[])
        for o in FILES:
            p = os.path.join(s["dir"], f"output.{o}.nc")
            if os.path.exists(p):
                st = file_stat(p)
                r["files"][o] = dict(size=st["size"], mtime=st["mtime"])
            else:
                r["missing"].append(o)
        for o, diag in (("0d", "energy"), ("1d", "zp_profiles")):
            p = os.path.join(s["dir"], f"output.{o}.nc")
            if not os.path.exists(p):
                continue
            try:
                traw = rd.load_diag(p, diag, names=["__none__"], dedup=False)[0]
                keep = rd.duplicate_mask(traw, rd.timed_period(p))
                r[o] = dict(n_raw=int(len(traw)), n=int(keep.sum()), dup=int((~keep).sum()),
                            t_first=float(traw[0]) if len(traw) else None,
                            t_last=float(traw[-1]) if len(traw) else None, period=rd.timed_period(p))
                if o in prev and r[o]["t_first"] is not None and r[o]["period"]:
                    gap = r[o]["t_first"] - prev[o]
                    r[o]["gap_prev"] = float(gap)
                    if gap > 1.5 * r[o]["period"] or gap <= 0:
                        notes.append(f"{s['name']} {o}: first record {r[o]['t_first']:.4f}, previous segment's last "
                                     f"{prev[o]:.4f} (gap {gap:.4f}, save_time {r[o]['period']:g})")
                if r[o]["dup"]:
                    notes.append(f"{s['name']} {o}: {r[o]['dup']} duplicate record(s) dropped by the reader")
                if r[o]["t_last"] is not None:
                    prev[o] = r[o]["t_last"]
            except Exception as e:
                r[o] = dict(error=f"{type(e).__name__}: {str(e)[:80]}")
                notes.append(f"{s['name']} {o}: unreadable ({r[o]['error']})")
        rows.append(r)
    # missing files: one note for a file type absent from every segment (e.g. kyenv before D1a), per segment otherwise
    for o in FILES:
        miss = [r["name"] for r in rows if o in r["missing"]]
        if miss and len(miss) == len(rows):
            notes.append(f"output.{o}.nc absent in all segments")
        elif miss:
            notes.append(f"output.{o}.nc missing in {', '.join(miss)}")
    return rows


def read_toml_dims(seg_dir):
    """Lx, Ly, Lz and save times from a segment's input.toml (box defaults 4 pi, 2 pi, 2 pi)."""
    fa = mods()["fa"]
    p = os.path.join(seg_dir, "input.toml")
    out = dict(Lx=4 * np.pi, Ly=2 * np.pi, Lz=2 * np.pi)
    if os.path.exists(p):
        inp = fa.parse_toml(open(p).read())
        dim = inp.get("dimensions", {})
        for k in ("Lx", "Ly", "Lz"):
            if k in dim:
                out[k] = float(dim[k])
    return out


def read_dt(paths0d):
    """per-record dt (group variable `dt`) aligned with load_diag(paths0d, 'energy') before sorting: same file / group
    order, same de-duplication (duplicate_mask with the first file's save_time)."""
    from netCDF4 import Dataset
    rd = mods()["rd"]
    ts, dts = [], []
    for p in paths0d:
        with Dataset(p) as ds:
            for g in sorted(ds.groups, key=int):
                grp = ds.groups[g]
                if "energy" not in grp.groups or len(grp["time"]) == 0:
                    continue
                ts.append(np.asarray(grp["time"][:], float))
                dts.append(np.asarray(grp["dt"][:], float))
    if not ts:
        return np.zeros(0), np.zeros(0)
    t, dt = np.concatenate(ts), np.concatenate(dts)
    keep = rd.duplicate_mask(t, rd.timed_period(paths0d[0]))
    return t[keep], dt[keep]


SCALARS = ("Q_es_over_QMHD", "Q_em_over_QMHD", "E_kx0_frac", "E_ky0kz0_frac", "dt_min")   # the zp_scalars Stage A uses


def read_0d(segs, notes=None):
    """0d series sorted by time (stable argsort, as campaign.subcrit_series): energy E, Q_over_QMHD, E_kx0 (if
    present), zp_scalars SCALARS, per-record dt. A zp_scalars group or dt series that cannot be aligned with the energy
    records (other times / lengths) is omitted / NaN, with a note appended to `notes` (the inventory notes)."""
    notes = [] if notes is None else notes
    rd = mods()["rd"]
    p0 = paths(segs, "0d")
    t, d = rd.load_diag(p0, "energy", ["E", "Q_over_QMHD", "E_kx0"])
    o = np.argsort(t, kind="stable")
    out = dict(t0=t[o], E0=d["E"][o], Q=d["Q_over_QMHD"][o])
    if "E_kx0" in d and np.ndim(d["E_kx0"]) == 1 and len(d["E_kx0"]) == len(t):
        out["E_kx0"] = d["E_kx0"][o]
    ts_, s = rd.load_diag(p0, "zp_scalars", list(SCALARS))
    if len(ts_) == len(t) and np.array_equal(ts_, t):
        for k in SCALARS:
            if k in s and np.ndim(s[k]) == 1:
                out["sc_" + k] = np.asarray(s[k], float)[o]
            else:
                notes.append(f"zp_scalars {k}: missing or not 1D: omitted")
    else:
        notes.append(f"zp_scalars ({len(ts_)} records) not aligned with the energy records ({len(t)}): all zp_scalars "
                     "omitted (Q_es/Q_em, dt_min, energy fractions)")
    tdt, dt = read_dt(p0)
    if len(tdt) == len(t) and np.array_equal(tdt, t):
        out["dt"] = dt[o]
    else:
        out["dt"] = np.full(len(t), np.nan)
        notes.append(f"dt ({len(tdt)} records) not aligned with the energy records ({len(t)}): dt set to NaN")
    return out, p0


def read_1d(segs, nx, ny, Lx, Ly):
    """zp_profiles through mean_profiles (as campaign.subcrit_series), sorted by time: t1, ky_line, kx_line, line_y,
    line_x (complex coefficients) and dBx_y (nt, ny) (= -d_y Psibar on the run's ny)."""
    rd = mods()["rd"]
    p1 = paths(segs, "1d")
    mp = rd.mean_profiles(p1, nx=nx, ny=ny, Lx=Lx, Ly=Ly)
    o = np.argsort(mp["t"], kind="stable")
    return dict(t1=np.asarray(mp["t"])[o], ky=np.asarray(mp["ky_line"], float), kx=np.asarray(mp["kx_line"], float),
                line_y=np.asarray(mp["line_y"])[o], line_x=np.asarray(mp["line_x"])[o],
                dBx_y=np.asarray(mp["dBx_y"])[o]), p1


def files_key(file_list, extra):
    """cache key: (path, size, mtime) of every file read + extra (window, definitions version, options)."""
    return json.dumps(dict(files=[[p, *(lambda s: (s.st_size, s.st_mtime_ns))(os.stat(p))] for p in file_list],
                           extra=extra), sort_keys=True)


def cache_load(path, key):
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["__key__"]) != key:
                return None
            return {k: z[k] for k in z.files if k != "__key__"}
    except Exception:
        return None


def cache_save(path, key, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, __key__=np.array(key), **{k: np.asarray(v) for k, v in d.items()})
    os.replace(tmp, path)


def assess_log(run):
    """decay checks and verdict lines of RUN/assess.log: (checks [(t, verdict, text)], verdict_lines [text])."""
    p = os.path.join(run, "assess.log")
    checks, verdicts = [], []
    if not os.path.exists(p):
        return checks, verdicts
    for line in open(p):
        m = re.search(r"check-decay (\S+) t=(\S+)(.*)", line)
        if m:
            checks.append((float(m.group(2)), m.group(1), line.strip()))
        elif ": t_sat" in line or "EARLY_STOP" in line or "FINAL" in line or "EXTEND" in line:
            verdicts.append(line.strip())
    return checks, verdicts


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def discover_runs(root, prefixes=None):
    """run folders of a campaign root (those with point.json and segments), or [root] if root is itself a run."""
    root = os.path.abspath(root.rstrip("/"))
    if os.path.exists(os.path.join(root, "point.json")):
        return os.path.dirname(root), [root]
    runs = sorted(d for d in glob.glob(os.path.join(root, "*"))
                  if os.path.isdir(d) and os.path.exists(os.path.join(d, "point.json")) and seg_names(d))
    if prefixes:
        runs = [r for r in runs if any(os.path.basename(r).startswith(p) for p in prefixes)]
    return root, runs
