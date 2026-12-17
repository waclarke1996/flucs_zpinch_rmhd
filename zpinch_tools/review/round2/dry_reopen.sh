P=/mnt/users/clarkew/flucs_work/runs/subcrit_pilot; PY=/mnt/users/clarkew/flucs_work/.venv/bin/python; C=/mnt/users/clarkew/flucs_work/flucs/zpinch_tools/stage4a/campaign.py
export HOME=/mnt/users/clarkew/flucs_work/runs/subcrit_rules_test/suite_24e57dd/mirror/home PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
export DISK_QUOTA_GB=150
export CAMPAIGN_TEST_DU="echo 142681338"      # du -s -k of the real home folder, 17 Dec 2026 (the mirror HOME has only links)
dry() { $PY $C "$@" 2>&1 | grep -v -i "cupy\|^ *$\|^---\|CUDA\|pip\|conda\|warn" ; }
dry reopen $P/K-P04B03-E1-T1 $P/L04-B01-T1 $P/L04-B00-T1 --t-end 14000 --cap 14000 --queue-rank 2 --dry-run
dry reopen $P/L04-B03-T1 --t-end 12000 --cap 12000 --queue-rank 5 --dry-run
