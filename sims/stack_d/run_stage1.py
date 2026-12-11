# run_stage1.py
#
# Stage 1 of the Stack D test: a FIXED network (no growing or pruning).
#   784 input lines (one per pixel, brighter = earlier)
#   -> N feature neurons (switch STDP, drain neuron, homeostasis)
#   -> 10 answer lines (dopamine).
#
# Run one group of experiments at a time:
#   python run_stage1.py sizes      100, 400 and 1600 feature neurons (3 passes)
#   python run_stage1.py long       1600 feature neurons, 10 passes (slow)
#   python run_stage1.py seed1      the 400-neuron comparisons again with seed 1 (seed2, ...)
#   python run_stage1.py suspects   one change at a time, to find what limits accuracy
#   python run_stage1.py timing     what if the winner isn't decided by who fires first
#   python run_stage1.py grace      wider 'before' window for rule 1
#   python run_stage1.py budget     smaller switch budget per neuron
#   python run_stage1.py size       threshold that grows with the number of switches on
#   python run_stage1.py big        6400 feature neurons (5 passes, slow)
#   python run_stage1.py big15      6400 feature neurons (15 passes, about 25 minutes)
#   python run_stage1.py pure       rule 1 exactly as written (no switch budget)
#   python run_stage1.py coin       coin chance 0.1, 0.3, 1.0
#   python run_stage1.py adaptive   leo's adaptive coin (compare with coin 0.3)
#   python run_stage1.py adaptive6  fixed vs adaptive coin with 6 passes
#   python run_stage1.py gate       leo's idea: dopamine only sets the coin chance
#   python run_stage1.py dopamine   dopamine baseline at the full running average
# Every run prints its result, and adds one line to results.txt.

import sys
import json
import stack_d as sd


def go(name, passes=1, out_passes=1, **changes):
    s = sd.default_settings()
    s.update(changes)
    net, res = sd.experiment(name, s, passes, data, out_passes=out_passes)
    res["settings"] = changes
    with open("results.txt", "a") as f:
        f.write(json.dumps(res) + "\n")


groups = sys.argv[1:] or ["sizes"]
data = sd.load_mnist()

for g in groups:
    if g == "sizes":
        for N in (100, 400, 1600):
            go(f"{N} feature neurons, 3 passes", passes=3, n_feat=N)
    elif g == "big":
        go("6400 feature neurons, 5 passes", passes=5, n_feat=6400)
    elif g == "pure":
        go("rule 1 exactly as written (no switch budget), 400 neurons, 3 passes",
           passes=3, n_feat=400, balance=False)
    elif g == "coin":
        for p in (0.1, 0.3, 1.0):
            go(f"coin chance {p}, 400 neurons, 3 passes", passes=3, n_feat=400, p_on=p, p_off=p)
    elif g == "adaptive":
        go("adaptive coin (0.3, cut to 10% after a flip, recovers over ~20 wins), 400 neurons, 3 passes",
           passes=3, n_feat=400, adapt_coin=True)
        # (the fixed-coin 0.3 run to compare with is in the "coin" group)
    elif g == "gate":
        go("dopamine only sets the coin (answer lines), 400 neurons, 3 passes",
           passes=3, n_feat=400, dopa_mode="gate")
        go("dopamine only sets the coin (whole chip), 400 neurons, 3 passes",
           passes=3, n_feat=400, dopa_mode="gate", gate_features=True)
    elif g.startswith("seed"):
        # the main 400-neuron comparisons again with another random seed
        # (usage: python run_stage1.py seed1 seed2 ...)
        sd_ = int(g[4:])
        tag = f", seed {sd_}"
        go("400 feature neurons, 3 passes" + tag, passes=3, n_feat=400, seed=sd_)
        go("rule 1 exactly as written (no switch budget), 400 neurons, 3 passes" + tag,
           passes=3, n_feat=400, balance=False, seed=sd_)
        go("coin chance 0.1, 400 neurons, 3 passes" + tag, passes=3, n_feat=400, p_on=0.1, p_off=0.1, seed=sd_)
        go("coin chance 1.0, 400 neurons, 3 passes" + tag, passes=3, n_feat=400, p_on=1.0, p_off=1.0, seed=sd_)
        go("adaptive coin, 400 neurons, 3 passes" + tag, passes=3, n_feat=400, adapt_coin=True, seed=sd_)
        go("dopamine baseline = full running average, 400 neurons, 3 passes" + tag,
           passes=3, n_feat=400, avg_scale=1.0, seed=sd_)
        go("dopamine only sets the coin (answer lines), 400 neurons, 3 passes" + tag,
           passes=3, n_feat=400, dopa_mode="gate", seed=sd_)
        go("dopamine only sets the coin (whole chip), 400 neurons, 3 passes" + tag,
           passes=3, n_feat=400, dopa_mode="gate", gate_features=True, seed=sd_)
    elif g == "suspects":
        # What holds accuracy back? Change one thing at a time (400 neurons, 3 passes).
        go("suspect: finer switches (104 per synapse, thresholds x4), 400 neurons, 3 passes",
           passes=3, n_feat=400, units=104, th0=1200.0, th_plus=80.0, init_max=52, out_init=52, th_out=20.0)
        go("suspect: 3 winners per picture (drain fires after 3 spikes), 400 neurons, 3 passes",
           passes=3, n_feat=400, drain_after=3)
        go("suspect: 16 time slots instead of 4, 400 neurons, 3 passes",
           passes=3, n_feat=400, steps=16)
        go("suspect: 2 time slots (pixel is simply on or off), 400 neurons, 3 passes",
           passes=3, n_feat=400, steps=2)
    elif g == "timing":
        # leo's suspect: winning by timing. 400 neurons, 3 passes.
        go("timing: winner decided at the end of the picture (most charge wins), 400 neurons, 3 passes",
           passes=3, n_feat=400, fire_at_end=True)
        go("timing: brighter = more spikes (rate), 8 steps, 400 neurons, 3 passes",
           passes=3, n_feat=400, input_mode="rate", steps=8)
        go("timing: brighter = more spikes (rate), 16 steps, 400 neurons, 3 passes",
           passes=3, n_feat=400, input_mode="rate", steps=16)
        go("timing: end-of-picture winner + 3 winners, 400 neurons, 3 passes",
           passes=3, n_feat=400, fire_at_end=True, drain_after=3)
    elif g == "grace":
        go("timing: wider 'before' window (+1 step), 400 neurons, 3 passes", passes=3, n_feat=400, grace=1)
        go("timing: wider 'before' window (+2 steps), 400 neurons, 3 passes", passes=3, n_feat=400, grace=2)
        go("timing: 16 slots + wider 'before' window (+6 steps), 400 neurons, 3 passes",
           passes=3, n_feat=400, steps=16, grace=6)
    elif g == "budget":
        # Size of each neuron's switch budget (set by the random start: 0..init_max on)
        for m in (5, 8):
            go(f"switch budget: start 0..{m} on (average {m / 2:.1f} of 26), 400 neurons, 3 passes",
               passes=3, n_feat=400, init_max=m)
    elif g == "size":
        # Big templates win just for being big. Try: threshold grows with switches on
        # (needs thresholds that can also fall, so homeo="target").
        go("thresholds that can fall (homeostasis 'target'), 400 neurons, 3 passes",
           passes=3, n_feat=400, homeo="target")
        go("threshold grows 0.5 packet per on-switch (+ 'target' homeostasis), 400 neurons, 3 passes",
           passes=3, n_feat=400, th_per_switch=0.5, th0=0.0, homeo="target")
    elif g == "big15":
        go("6400 feature neurons, 15 passes", passes=15, n_feat=6400)
    elif g == "long1":
        go("1600 feature neurons, 10 passes, seed 1", passes=10, n_feat=1600, seed=1)
    elif g == "long":
        go("1600 feature neurons, 10 passes", passes=10, n_feat=1600)
    elif g == "adaptive6":
        go("fixed coin 0.3, 400 neurons, 6 passes", passes=6, n_feat=400)
        go("adaptive coin, 400 neurons, 6 passes", passes=6, n_feat=400, adapt_coin=True)
    elif g == "dopamine":
        go("dopamine baseline = full running average (leo's first version), 400 neurons, 3 passes",
           passes=3, n_feat=400, avg_scale=1.0)
    else:
        raise SystemExit("unknown group " + g)
