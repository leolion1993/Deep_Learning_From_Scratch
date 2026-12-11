# run_stage2.py
#
# Stage 2 of the Stack D test: "Stack D v2" (stack_d2.py) = stage 1 plus
# rules 2 and 3 (floating budgets, 20-30 switches from one fixed pool,
# pruning, rerouting, recycling) and dopamine that only sets the coin.
#
# Run one group at a time:
#   python run_stage2.py v2b_400          400 feature neurons, 3 passes, 2 seeds (about 5 minutes)
#   python run_stage2.py agreed_400       v2 exactly as agreed (dopamine sets the coin chip-wide)
#   python run_stage2.py fixed_threshold  no adaptive threshold, the budget alone balances
#   python run_stage2.py v2b_1600         1600 feature neurons, 10 passes (slow)
#   python run_stage2.py v2b_6400         6400 feature neurons, 15 passes (about 35 minutes)
#   python run_stage2.py none_6400        6400 neurons with all the new structure off (about 30 minutes)
#   python run_stage2.py ablate_a         400 neurons, switching off one new piece at a time (part a)
#   python run_stage2.py ablate_b         ... (part b)
# Every run prints its result and adds one line to results_stage2.txt.
# Stage 1 numbers to compare with are in results.txt.

import sys
import json
import stack_d as sd
import stack_d2 as s2


def go(name, passes=3, **changes):
    s = s2.default_settings()
    s.update(changes)
    net, res = sd.experiment(name, s, passes, data, out_passes=1, cls=s2.StackD2)
    res["settings"] = changes
    with open("results_stage2.txt", "a") as f:
        f.write(json.dumps(res) + "\n")


data = sd.load_mnist()
for g in sys.argv[1:] or ["v2b_400"]:
    # "v2b" = the defaults in stack_d2.py: rules 2 and 3 on, features learn on
    # every picture, dopamine steers the answer lines (stage 1 way).
    # "v2 as agreed" = dopamine only sets the coin, for the whole chip.
    agreed = dict(dopa_mode="gate", gate_features=True)
    if g == "v2b_400":
        go("v2b, 400 neurons, 3 passes", n_feat=400)
        go("v2b, 400 neurons, 3 passes, seed 1", n_feat=400, seed=1)
    elif g == "agreed_400":
        go("v2 as agreed (dopamine sets the coin chip-wide), 400 neurons, 3 passes", n_feat=400, **agreed)
        go("v2 as agreed, seed 1, 400 neurons, 3 passes", n_feat=400, seed=1, **agreed)
    elif g == "fixed_threshold":
        go("v2b with fixed thresholds (budget alone balances), 400 neurons, 3 passes", n_feat=400, th_plus=0.0)
    elif g == "v2b_1600":
        go("v2b, 1600 neurons, 10 passes", passes=10, n_feat=1600)
    elif g == "v2b_6400":
        go("v2b, 6400 neurons, 15 passes", passes=15, n_feat=6400)
    elif g == "none_6400":
        go("v2b with none of the new structure, 6400 neurons, 15 passes", passes=15, n_feat=6400,
           float_budget=False, float_switches=False, prune=False, reroute=False, recycle=False)
    elif g == "ablate_a":
        go("v2b without floating budget, 400 neurons, 3 passes", n_feat=400, float_budget=False)
        go("v2b without the 20-30 switch float, 400 neurons, 3 passes", n_feat=400, float_switches=False)
        go("v2b without pruning and rerouting, 400 neurons, 3 passes", n_feat=400, prune=False, reroute=False)
    elif g == "ablate_b":
        go("v2b without recycling, 400 neurons, 3 passes", n_feat=400, recycle=False)
        go("v2b without the wider window, 400 neurons, 3 passes", n_feat=400, grace=0)
        go("v2b with none of the new structure (budget, float, prune, reroute, recycle off), 400 neurons, 3 passes",
           n_feat=400, float_budget=False, float_switches=False, prune=False, reroute=False, recycle=False)
    else:
        raise SystemExit("unknown group " + g)
