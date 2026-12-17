#!/usr/bin/env python3
"""
Rehearsal of round2_commands.txt steps 1-7 (workers made, nothing submitted) in an isolated HOME = DIR/home: flucs is a git
clone (branch pilot-fixes merged into its zpinch; the push lines are left out), runs/stage4a and runs/tools are copies of the live
files, runs/subcrit_pilot holds copies of the runs involved (own point.json, FINAL, logs, queue; links to the output files), all
else are links. Checks that nothing in the real pilot, the live tools or the real repo changes.   python rehearse.py DIR DU_KIB
"""
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys

W = "/mnt/users/clarkew/flucs_work"
D = os.path.abspath(sys.argv[1])
H = os.path.join(D, "home", "flucs_work")
RUNS = ["K-P04B03-E03-T1", "K-P04B05-E1-T2", "K-P04B05-E1-T1", "K-P04B03-E1-T1", "L04-B05-T1", "L04-B03-T1", "L04-B01-T1", "L04-B00-T1"]


def state():
    h = hashlib.md5()
    for r in (f"{W}/runs/subcrit_pilot", f"{W}/runs/stage4a", f"{W}/runs/tools"):
        for d, ds, fs in os.walk(r):
            ds.sort()
            for f in sorted(fs) + ds:
                s = os.lstat(os.path.join(d, f))
                h.update(f"{d}/{f} {s.st_size} {s.st_mtime_ns}\n".encode())
    g = subprocess.run(["git", "-C", f"{W}/flucs", "for-each-ref"], capture_output=True, text=True).stdout
    return h.hexdigest(), g


before = state()
os.makedirs(f"{H}/runs/subcrit_pilot")
for f in os.listdir(W):
    if f not in ("runs", "flucs") and not f.startswith("bash"):
        os.symlink(f"{W}/{f}", f"{H}/{f}")
for f in os.listdir(f"{W}/runs"):
    if f not in ("stage4a", "tools", "subcrit_pilot", "review"):
        os.symlink(f"{W}/runs/{f}", f"{H}/runs/{f}")
shutil.copytree(f"{W}/runs/review", f"{H}/runs/review", ignore=shutil.ignore_patterns("stageA_before_1e4", "*.png", "__pycache__"))
for s in ("stage4a", "tools"):
    os.makedirs(f"{H}/runs/{s}")
    for f in os.listdir(f"{W}/runs/{s}"):
        p = f"{W}/runs/{s}/{f}"
        if os.path.isfile(p) and os.path.getsize(p) < 2e6:
            shutil.copy2(p, f"{H}/runs/{s}/{f}")
        elif os.path.isdir(p) and f != "__pycache__":
            os.symlink(p, f"{H}/runs/{s}/{f}")
P = f"{H}/runs/subcrit_pilot"
for q in ("queue", "lines"):
    shutil.copytree(f"{W}/runs/subcrit_pilot/{q}", f"{P}/{q}")
os.makedirs(f"{P}/workers")
for r in RUNS:
    s, d = f"{W}/runs/subcrit_pilot/{r}", f"{P}/{r}"
    os.makedirs(d)
    for f in os.listdir(s):
        if os.path.isdir(f"{s}/{f}"):
            os.makedirs(f"{d}/{f}")
            for x in os.listdir(f"{s}/{f}"):
                if x.endswith(".nc"):
                    os.symlink(f"{s}/{f}/{x}", f"{d}/{f}/{x}")
                elif x in ("SEG_OK", "input.toml"):
                    shutil.copy2(f"{s}/{f}/{x}", f"{d}/{f}/{x}")
        elif not f.endswith(".nc"):
            shutil.copy2(f"{s}/{f}", d)
git = ["git", "-c", "user.name=rehearsal", "-c", "user.email=none"]
subprocess.run(["git", "clone", "-q", "--no-hardlinks", "-b", "zpinch", f"{W}/flucs", f"{H}/flucs"], check=True)
subprocess.run(git + ["-C", f"{H}/flucs", "merge", "-q", "--no-ff", "origin/pilot-fixes", "-m", "Merge pilot-fixes"], check=True)

txt = open(f"{W}/runs/review/round2/round2_commands.txt").read()
keep = []
for ln in txt.splitlines():
    if "git -C $F push" in ln or "subcrit_status" in ln or ln.startswith("grep") or ln.startswith("ls $P/queue/claimed"):
        continue                                            # push, submission, progress: not rehearsed
    if re.match(r"# \d\.", ln):
        keep.append(f"echo; echo '=== {ln[2:60]}'")
    keep.append(ln)
env = dict(os.environ, HOME=f"{D}/home", PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore", CAMPAIGN_TEST_DU=f"echo {sys.argv[2]}")
p = subprocess.run(["bash", "-c", "\n".join(keep)], capture_output=True, text=True, env=env, cwd=D)
out = "\n".join(x for x in (p.stdout + p.stderr).splitlines() if x.strip() and not re.search("cupy|CUDA|pip |conda|^---|warn|Follow|packages|existing|Refer", x, re.I))
print(out.replace(W, "W").replace(H, "H"))
print("=== checks")
for q in ("T1", "T2"):
    print("todo", q, sorted(os.listdir(f"{P}/queue/todo/{q}")))
print("segments:", {os.path.basename(r): len(glob.glob(f"{r}/t[0-9]*")) for r in sorted(glob.glob(f"{P}/*-T?"))})
print("real pilot, live tools and repo refs unchanged:", state() == before)
