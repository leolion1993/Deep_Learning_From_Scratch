# run_stage3.py
#
# Stage 3: leo's core spec (SPEC.md), built in steps (stack_d3.py).
#   python run_stage3.py step1_400     step 1 (core), 400 neurons, 3 passes
#   python run_stage3.py step1_1600    step 1, 1600 neurons, 10 passes
#   python run_stage3.py step1_6400    step 1, 6400 neurons, 15 passes (slow)
#   python run_stage3.py step2_400     step 2 (+ growth and recycling), 400 neurons
#   python run_stage3.py step2_1600    step 2, 1600 neurons, 10 passes
#   python run_stage3.py step2_6400    step 2, 6400 neurons, 15 passes (slow)
# Every run prints its result and adds one line to results_stage3.txt.
# Compare with v2b: 87.5% / 90.4% / 88.5% at 400 / 1600 / 6400.

import sys
import json
import stack_d as sd
import stack_d3 as s3


def go(name, passes=3, **changes):
    s = s3.default_settings()
    s.update(changes)
    net, res = sd.experiment(name, s, passes, data, out_passes=1, cls=s3.StackD3)
    res["settings"] = changes
    with open("results_stage3.txt", "a") as f:
        f.write(json.dumps(res) + "\n")


STEP2 = dict(grow=True, p_grow=0.01, p_idle=0.005)
data = sd.load_mnist()
for g in sys.argv[1:] or ["step1_400"]:
    if g == "step1_400":
        go("step 1 (core), 400 neurons, 3 passes", n_feat=400)
    elif g == "step1_1600":
        go("step 1 (core), 1600 neurons, 10 passes", passes=10, n_feat=1600, groups=4)
    elif g == "step1_6400":
        go("step 1 (core), 6400 neurons, 15 passes", passes=15, n_feat=6400, groups=4)
    elif g == "step2_400":
        go("step 2 (+ growth/recycling), 400 neurons, 3 passes", n_feat=400, **STEP2)
    elif g == "step2_1600":
        go("step 2 (+ growth/recycling), 1600 neurons, 10 passes", passes=10, n_feat=1600, **STEP2)
    elif g == "step2_6400":
        go("step 2 (+ growth/recycling), 6400 neurons, 15 passes", passes=15, n_feat=6400, **STEP2)
    else:
        raise SystemExit("unknown group " + g)
