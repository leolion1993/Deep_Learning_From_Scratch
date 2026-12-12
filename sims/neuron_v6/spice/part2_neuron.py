# part2_neuron.py : the whole SPICE neuron next to the Python neuron.
# Same inputs as ../demo.py (4 data points -> 25 lines each, 1 switch on per
# point). The Python neuron gets the numbers SPICE measured (below), passed in
# here only: ../neuron.py itself is NOT changed.
# Run:  python part2_neuron.py      (about 2 minutes)

import os
import sys
import numpy as np
import build as b
import spice

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import neuron as py   # leo's Python neuron (read only)

p = dict(b.DEFAULT, vbase=3 * 16.25e-3)   # base = 3 line-charges, like Python
inputs = [[1, 0, 0, 0]] * 3 + [[0, 0, 0, 0]] * 2 + [[1, 1, 1, 1]] * 4 + [[0, 0, 0, 0]] * 4 + [[1, 1, 1, 1]]
nt = len(inputs)

points_on_line, switch_on = py.wire_lines(4)
signals = [[d[points_on_line[i][0]] for d in inputs] for i in range(100)]
body = b.globals_(p, nt) + b.neuron("A", p, b.no_mismatch(100), switch_on, signals)
r = spice.run("p2_demo", body, f"tran 2n {nt*b.T}\nwrdata OUT v(coreA) v(thA) v(fireA)")
t = b.sample_times(nt)
q = 16.25
core = b.at(r, "v(corea)", t["settled"]) * 1e3 / q
th = b.at(r, "v(tha)", t["settled"]) * 1e3 / q
fired = b.at(r, "v(firea)", t["end"] - 240e-9) > 0.9

# measured threshold steps (in line-charges), from the threshold right after each fire
th_end = b.at(r, "v(tha)", t["end"]) * 1e3 / q
th_start = b.at(r, "v(tha)", t["before"]) * 1e3 / q

# Python neuron with SPICE-measured numbers (passed in, file unchanged)
py.CHARGE_PER_LINE = 1.0
py.CORE_LEAK = 0.92        # part1 1d, bucket leak at ~1-10 line-charges
py.BASE_THRESHOLD = 3.0
py.THRESHOLD_STEP = 1.0    # tap with 2.3 fF (measured below)
py.THRESHOLD_LEAK = 0.8
n = py.Neuron(4)
out = ["tick  input          SPICE core  thr  fire   |  Python core  thr  fire"]
for k, d in enumerate(inputs):
    f = n.tick(d)
    out.append(f"{k:4d}  {d}    {core[k]:5.2f}  {th[k]:5.2f}  {'FIRE' if fired[k] else '    '}   |"
               f"  {n.core_checked:5.2f}  {n.threshold_checked:5.2f}  {'FIRE' if f else ''}")
steps = (th_end - th_start)[fired]
out.append("")
out.append("SPICE threshold step per fire (line-charges): " + " ".join(f"{s:.2f}" for s in steps))
print("\n".join(out))
with open("results/part2_output.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
