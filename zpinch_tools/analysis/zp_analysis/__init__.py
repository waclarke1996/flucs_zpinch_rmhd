"""
zp_analysis -- analysis of FLUCS Z-pinch runs (chains of t????/ segments) from their run-time outputs.

Stage A (this version): inventory, time histories, window statistics, histograms, streamer phase, streamer-frame
profiles and memory times (zpinch_docs/ANALYSIS.md). Stages B (spectra, resolution) and C (transfers, D1a closure)
are specified in ANALYSIS.md and plug in as further `stage_*.py` modules.

Modules: env (import set-up), io (segments, inventory, reading, cache), defs (derived quantities), stats (windows,
means, errors, autocorrelation), figs (plotting only), stage_a (per-run Stage A), campaign (per-campaign outputs).
"""
DEFS_VERSION = "A.1 (2026-12-11)"
