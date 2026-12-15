#!/bin/bash
# subcrit_mirror_home.sh DIR -- test the tracked campaign tools as they will be AFTER deployment, without touching the
# live copies (runs/stage4a, runs/tools). Makes DIR/home/flucs_work = symbolic links to everything in ~/flucs_work, except
# runs/stage4a and runs/tools: real folders whose files link to the live ones, with every tracked file of
# flucs/zpinch_tools/{stage4a,tools} copied over them. Then run a test with HOME=DIR/home: campaign.py, zp_analysis,
# f_analyse ... find the new stationarity.py etc. under ~/flucs_work/runs. DIR must not exist. Prints DIR/home.
# NOTE: every other folder is the real one (through a link): give tests their own output folders.
set -eu
W=~/flucs_work
D=$(realpath -m "$1")
[ -e "$D" ] && { echo "$D exists" >&2; exit 2; }
M=$D/home/flucs_work
mkdir -p "$M/runs"
for f in "$W"/* "$W"/.venv; do [ "$(basename "$f")" = runs ] || ln -s "$f" "$M/"; done
for f in "$W"/runs/*; do
    case "$(basename "$f")" in stage4a|tools) ;; *) ln -s "$f" "$M/runs/" ;; esac
done
for s in stage4a tools; do
    mkdir "$M/runs/$s"
    for f in "$W/runs/$s"/*; do [ "$(basename "$f")" = __pycache__ ] || ln -s "$f" "$M/runs/$s/"; done
    for f in $(git -C "$W/flucs" ls-files "zpinch_tools/$s" | grep -E "^zpinch_tools/$s/[^/]+$"); do
        rm -f "$M/runs/$s/$(basename "$f")"          # the link, never its target
        cp -p "$W/flucs/$f" "$M/runs/$s/"
    done
done
echo "$D/home"
