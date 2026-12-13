# Calibration scripts (SPICE -> Python tables)
These run ngspice on the PR 7 branch circuit files (`sims/neuron_v6/spice/`, branch
`claude/project-thread-o4iojs`). `common.py` points at a checkout of that branch (path `B`).
- `sw.py`: memory capacitor speed (V/s) vs memory voltage: latch only, strengthen on, weaken on -> `../spice_tables/switch_rates.npz`
- `line.py`, `linew.py`: line transistor current, ON / OFF / in between -> `../spice_tables/linew.npy`
- `ftab.py`: current into the neuron core vs core voltage, input current, adaptation -> `../spice_tables/ftab.npz`
- `tran.py N`: full neuron + calcium with N ON lines active 50 ms, then quiet (calcium curves, core-high share)
- `fit.py`: reads the above to get spike point, dead time, calcium jumps and leak
