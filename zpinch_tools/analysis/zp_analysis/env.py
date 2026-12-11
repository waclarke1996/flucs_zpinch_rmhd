"""
Import set-up: the project code whose definitions Stage A reuses (never edited here).

    campaign   ~/flucs_work/runs/stage4a/campaign.py   (the live copy the lane workers run; zpinch_tools/stage4a/ holds
                                                         the synced repo copy; README.txt records both md5s)
    f_analyse  ~/flucs_work/runs/stage4a/f_analyse.py
    two_state  ~/flucs_work/runs/tools/two_state.py
    zpinch_runtools  ~/flucs_work/reference/curvy3d/zpinch_runtools.py
    readers    flucs.systems.zpinch_fourier.zpinch_readers (~/flucs_work/flucs/src)

The sys.path additions are campaign.py's own `_imports()` (reference/curvy3d, runs/tools, flucs/src) plus the
campaign.py folder. ZP_CAMPAIGN_DIR overrides the campaign.py folder (tests only).
"""
import hashlib
import os
import subprocess
import sys
import warnings

HOME = os.path.expanduser("~/flucs_work")
CAMPAIGN_DIR = os.environ.get("ZP_CAMPAIGN_DIR", os.path.join(HOME, "runs", "stage4a"))
REPO = os.path.join(HOME, "flucs")
REPO_CAMPAIGN = os.path.join(REPO, "zpinch_tools", "stage4a", "campaign.py")
ANALYSIS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_M = {}


def mods():
    """dict of the imported project modules: campaign, fa (f_analyse), ts (two_state), zr (zpinch_runtools), rd (readers)."""
    if _M:
        return _M
    if CAMPAIGN_DIR not in sys.path:
        sys.path.insert(0, CAMPAIGN_DIR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import campaign
        campaign._imports()
        import f_analyse as fa
        import two_state as ts
        import zpinch_runtools as zr
        from flucs.systems.zpinch_fourier import zpinch_readers as rd
    _M.update(campaign=campaign, fa=fa, ts=ts, zr=zr, rd=rd)
    return _M


def md5(path):
    try:
        return hashlib.md5(open(path, "rb").read()).hexdigest()
    except OSError:
        return None


def git_short(path):
    """short hash of the git HEAD containing path, '+dirty' if files under path differ from HEAD or are untracked
    (__pycache__ is git-ignored)."""
    try:
        h = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           check=True).stdout.strip()
        d = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=normal", "--", "."],
                           capture_output=True, text=True).stdout.strip()
        return h + ("+dirty" if d else "")
    except Exception:
        return "unknown"


def provenance_code():
    """versions of every piece of code a Stage A number depends on."""
    m = mods()
    out = dict(analysis_git=git_short(ANALYSIS_DIR), flucs_src_git=git_short(os.path.join(REPO, "src")))
    for k in ("campaign", "fa", "ts", "zr"):
        f = m[k].__file__
        out[f"{k}_file"] = f
        out[f"{k}_md5"] = md5(f)
    out["campaign_repo_md5"] = md5(REPO_CAMPAIGN)
    out["readers_file"] = m["rd"].__file__
    out["readers_md5"] = md5(m["rd"].__file__)
    return out
