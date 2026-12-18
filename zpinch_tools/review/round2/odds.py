#!/usr/bin/env python3
"""Section 3.7: the pilot report's extension odds (pilot_1e4/extend_odds.py, unchanged) applied to the four runs of round 2 that
are not settled; writes runs/review/round2/extend_odds.csv. Only the run list and the output folder differ (rcommon)."""
import os
import sys

import rcommon

rcommon.RUNS = ["L04-B01-T1", "L04-B00-T1", "K-P04B03-E1-T1", "K-P04B05-E1p-T2"]
sys.modules["pcommon"] = rcommon
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pilot_1e4"))
import extend_odds  # noqa: E402

if __name__ == "__main__":
    extend_odds.main()
