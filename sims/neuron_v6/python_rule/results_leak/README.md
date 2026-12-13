# Leaky switches (leo 2026-12-13)
Per-switch leak toward OFF, median 0.5 V/s, log-normal spread sigma 0.5 (2%-98%: 0.14-1.3 V/s).
Variant a: latch kept at x0.25 strength. Variant b: no latch (memory capacitor = analog weight).
Fix-1 settings otherwise (slow calcium, jumps x0.5). Files: a_X / b_X = patterns.py case X (1.2 s);
wta_a/b_* = 5-neuron test with pattern starters (2.4 s).
Leak sources: Liu et al., ISCA 2013 (DRAM retention: >=4x spread across cells; retention -39% per +10 C);
Hamamoto 1998 (DRAM retention: log-normal main distribution plus tail; cited, not re-read).
SPICE check (calibration/leak.py, latch removed): this cell's memory node leaks DOWN (toward ON):
14 mV/s at 27 C, ~0.55 V/s at 60 C. Forgetting needs the leak toward OFF; the model assumes that direction.
