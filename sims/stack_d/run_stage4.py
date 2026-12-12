# run_stage4.py
#
# Stage 4: the 10-million-switch chip (stack_d4.py). The sweep: switches per
# neuron at a fixed 10 million total (more switches each = fewer neurons).
#   python run_stage4.py sweep        1,000 / 2,500 / 5,000 / 10,000 switches per neuron, 1 pass each
#   python run_stage4.py s1000 (or s2500, s5000, s10000)   one of them, 3 passes
# Every run adds one line to results_stage4.txt.

import sys
import json
import stack_d as sd
import stack_d4 as s4


def go(name, passes=1, **changes):
    s = s4.default_settings()
    s.update(changes)
    net, res = sd.experiment(name, s, passes, data, out_passes=1, cls=s4.StackD4)
    res["settings"] = changes
    with open("results_stage4.txt", "a") as f:
        f.write(json.dumps(res) + "\n")


data = sd.load_mnist()
for g in sys.argv[1:] or ["sweep"]:
    if g == "sweep":
        for S in (1000, 2500, 5000, 10000):
            go(f"{S:,} switches per neuron ({10_000_000 // S:,} neurons), 1 pass", sw_per_neuron=S)
    elif g.startswith("s") and g[1:].isdigit():
        S = int(g[1:])
        go(f"{S:,} switches per neuron ({10_000_000 // S:,} neurons), 3 passes", passes=3, sw_per_neuron=S)
    else:
        raise SystemExit("unknown group " + g)
